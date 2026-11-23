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
    def __init__(self, key, client=None):
        if not isinstance(key, str) or not key.strip() or any(c.isspace() for c in key):
            raise ProviderError('an API key without whitespace is required')
        import httpx
        self._key = key
        # Explicitly disable transport retries and redirects. Read timeout allows
        # a cold model to complete without resubmitting an ambiguously charged call.
        self._client = client or httpx.Client(timeout=httpx.Timeout(180.,connect=15.),
            follow_redirects=False,transport=httpx.HTTPTransport(retries=0))
        self.last_diagnostics = {}

    def _request(self, path, body=None):
        import time
        payload = None if body is None else json.dumps(body,allow_nan=False,ensure_ascii=False).encode()
        if payload is not None and len(payload)>8192:
            raise ProviderError('local provider request exceeds 8192 bytes')
        if not (path.startswith('/api/models?') or path=='/api/openai/v1/models' or path=='/api/openai/v1/chat/completions'):
            raise ProviderError('unapproved provider endpoint')
        start=time.monotonic();stage='connect';self.last_diagnostics={'transport':'httpx','automatic_retries':0}
        try:
            with self._client.stream('GET' if body is None else 'POST',BASE+path,content=payload,
                    headers={'Authorization':'Bearer '+self._key,'X-API-Key':self._key,
                             'Content-Type':'application/json','Accept':'application/json'}) as response:
                self.last_diagnostics.update(status_code=response.status_code,
                    content_type=response.headers.get('content-type',''),content_encoding=response.headers.get('content-encoding',''))
                if response.is_redirect:raise ProviderError('provider redirect refused; no credentials forwarded')
                if response.is_error:raise ProviderError('provider HTTP '+str(response.status_code)+'; no automatic retry')
                stage='read';parts=[];size=0
                for part in response.iter_bytes():
                    size+=len(part)
                    if size>2*1024*1024:raise ProviderError('provider response too large')
                    parts.append(part)
                stage='decode';raw=b''.join(parts);self.last_diagnostics['decoded_bytes']=size
                result=json.loads(raw)
                if not isinstance(result,dict):raise ProviderError('invalid provider response')
                return result
        except ProviderError:
            raise
        except Exception as exc:
            # Only class names, phase and numeric metadata are persisted. Never
            # include request headers, exception messages, response bodies or keys.
            self.last_diagnostics.update(error_type=type(exc).__name__,error_phase=stage)
            raise ProviderError('provider '+stage+' failed ('+type(exc).__name__+'); no automatic retry') from None
        finally:self.last_diagnostics['seconds']=round(time.monotonic()-start,3)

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
