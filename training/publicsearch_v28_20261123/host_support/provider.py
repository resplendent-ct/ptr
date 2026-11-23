"""Credential-bearing local host only; never imported by the contest participant."""
import json
import re
import urllib.error
import urllib.request

BASE = 'https://pytrio.com'


class ProviderError(RuntimeError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise ProviderError('provider redirect refused; no credentials forwarded')


def select_model(names, requested=None):
    names = [name for name in names if isinstance(name, str)]

    def size(name):
        if 'qwen' not in name.lower() or any(x in name.lower() for x in ('embedding', 'rerank')):
            return None
        match = re.search(r'(?<![\d.])(\d+(?:\.\d+)?)B\b', name, re.I)
        return float(match[1]) if match else None

    eligible = [n for n in names if size(n) is not None and 0 < size(n) <= 27]
    if requested:
        if requested not in eligible:
            raise ProviderError('requested Qwen model is unavailable or outside the local size guard')
        return requested
    for preferred in ('Qwen/Qwen3.5-4B', 'Qwen/Qwen3-4B-Instruct-2507'):
        if preferred in eligible:
            return preferred
    if not eligible:
        raise ProviderError('no eligible Qwen model found; do not fall back to another provider/model')
    # Parameter size is only a conservative heuristic, not a price quote.
    return min(eligible, key=lambda name: (size(name), name))


class PyTrioProvider:
    def __init__(self, key, opener=None):
        if not isinstance(key, str) or not key.strip() or any(c.isspace() for c in key):
            raise ProviderError('an API key without whitespace is required')
        self._key = key
        self._opener = opener or urllib.request.build_opener(NoRedirect())

    def _request(self, path, body=None):
        payload = None if body is None else json.dumps(body, allow_nan=False, ensure_ascii=False).encode()
        if payload is not None and len(payload) > 8192:
            raise ProviderError('local provider request exceeds 8192 bytes')
        request = urllib.request.Request(BASE + path, data=payload, headers={
            'Authorization': 'Bearer ' + self._key, 'X-API-Key': self._key,
            'Content-Type': 'application/json'})
        try:
            with self._opener.open(request, timeout=90) as response:
                raw = response.read(2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024:
                raise ProviderError('provider response too large')
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ProviderError('invalid provider response')
            return result
        except urllib.error.HTTPError as exc:
            # Never echo server bodies, URLs, headers or underlying exception text.
            raise ProviderError('provider HTTP ' + str(exc.code) + '; no automatic retry') from None
        except ProviderError:
            raise
        except Exception:
            raise ProviderError('provider connection or response failed; no automatic retry') from None

    def discover(self, requested=None):
        names = []
        for offset in range(0, 1000, 100):
            result = self._request('/api/models?limit=100&offset=' + str(offset))
            items = result.get('items')
            if not isinstance(items, list):
                raise ProviderError('invalid model catalog')
            names.extend(item.get('model_id') for item in items if isinstance(item, dict))
            if len(items) < 100:
                break
        else:
            raise ProviderError('model catalog exceeds bounded discovery limit')
        return select_model(names, requested)

    def complete(self, model, messages, options):
        if set(options) - {'max_tokens', 'temperature', 'enable_thinking'}:
            raise ProviderError('unsupported local model options')
        maximum = options.get('max_tokens')
        if type(maximum) is not int or not 1 <= maximum <= 512:
            raise ProviderError('invalid local output cap')
        result = self._request('/api/openai/v1/chat/completions', {
            'model': model, 'messages': messages, 'max_tokens': maximum,
            'temperature': 0, 'enable_thinking': False, 'stream': False})
        if not isinstance(result.get('id'), str) or not result['id'] or not result.get('choices'):
            raise ProviderError('provider receipt ID or completion missing; do not retry automatically')
        return result


class OfflineProvider:
    """Protocol fixture, not Qwen reasoning and not a paid usage measurement."""
    def __init__(self):
        self.calls = 0

    def complete(self, model, messages, options):
        self.calls += 1
        context = json.loads(messages[-1]['content'].split('CASE_DATA=', 1)[1])
        allowed = context['allowed_families']
        family = 'clean_polish' if 'clean_polish' in allowed else allowed[0]
        proposal = {'family': family, 'reason': 'Offline fixture only: exercise the guarded training path.',
                    'selection_rule': 'host_rmse_improves_mae_nonregressing'}
        return {'id': 'offline-fixture-' + str(self.calls),
                'choices': [{'message': {'content': json.dumps(proposal)}}],
                'usage': {'prompt_tokens': 1000, 'completion_tokens': 90, 'total_tokens': 1090}}
