# v57: complete A execution path from the official initial checkpoint

This candidate fixes the missing prerequisite path that left v56 residual training unused in the platform trial. B/C remain on the locked v55 implementation.

A successful source-bank experiment now schedules margin_source_recovery and, if it passes the unchanged validation guards, source_residual_recovery within the original time budget. Missing prerequisites receive a bounded probe before optional refinement. Failed or exhausted prerequisites still retain the parent; no round number, hidden label, or evaluation identity controls this path.

The compact planner context exposes the actual method flags and prerequisite rationale. Every A round records inherited and selected branch state, residual optimizer steps, coefficient digest/norm, active source gate cells, and changes to public validation predictions. This distinguishes offering, training, accepting, and affecting predictions.

Local verification starts from cpu-a-guide-20261110-v1/checkpoint.npz with SHA-256 fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757, newly checked against the official download. It carries the selected checkpoint and serialized state through all ten SDK rounds. Local chronological source partitions and simulated planning replies are not the platform stream, real Qwen calls, or evidence of platform performance.

Build with `sh build-image.sh`. The script checks the existing v55 base image and preserves its numerical libraries and native C binary. It writes `../ptr-harness-a-path-v57-sdk104.tar`. No training checkpoint, raw dataset, or credential is embedded.

Status: matched ten-round local development and frozen Linux confirmation completed; the selected residual changes predictions in both. One historical stage regresses in F1 and accuracy in Linux confirmation; aggregate means and worst-stage measures improve. Platform validation is pending; no platform improvement claimed.
