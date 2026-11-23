# v28 A source continuation with early checkpoint selection

This immutable research snapshot continues v27 and the GitHub v26 curriculum. It separates the source pair-bank and class-conditional drift mechanisms rather than requiring both and selecting only their fully ramped endpoint.

`a_source_curriculum.py` classifies routes using source support and inherited branch state. With at least 2,800 training rows and 24 examples of each class, a parent without these corrections can compare joint, pair-bank-only, and drift-only introduction. Already inherited branches are never removed. Routes allow selection from epoch 1, use patience 6/minimum 6 epochs, and stop at 16 epochs. Fitting, source transforms, scalers, inherited Adam and real network updates retain v27 semantics.

The research controller at `training/publicsearch_v28_20261123/optimize_a.py --workspace WORKSPACE` compares the three frozen mechanisms with FLAML CFO, then confirms the winning route with seeds 43/44 and retains seed 42. It starts from the separately stored, verified v27 margin checkpoint. It does not import another machine's trained model. The data and weights are intentionally absent from Git.

Selection retains the unchanged pooled accuracy/F1 guard, old Batch2 accuracy/F1 guard, and equal-domain mean/worst F1 objective. The fixed source hash split excludes Batch10. The optional post-freeze audit only reports historically reused Batch10 development data, never independent hidden results. Three seeds change inherited optimizer ordering, not every deterministic fitted expert.

SwanLab keeps `A-Harness` and exactly the original 60 A metric keys. Each epoch's `selection/eligible` now records actual gate feasibility, including non-selected feasible epochs. Final-checkpoint metrics still identify the selected epoch. Extra diagnostics stay in configuration/evidence. Historical train LOO excludes exact gas-pair references only, not full expert refits.

The one-shot Qwen advisory has its own persisted receipt/status. The user confirmed sufficient shared balance; no budget was reset or failed reservation refunded. The generation attempt failed without verified usage or usable advice, so no automatic retry was sent. Local measured comparisons completed independently. No Qwen output is fabricated or treated as a platform receipt.

Official SDK 1.0.4 and B/C prediction/training mechanisms are unchanged. No platform run or production registry promotion is claimed. The test fixture can locate separate development packs through `PTR_WORKSPACE`.

See `research/windows-generalization-v28` for measured outcomes, limitations and SwanLab receipts.
