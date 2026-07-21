# HyTG-SP-GIN v1.7.1 RNG-aligned private adapter

Changes:
1. Skip the adapter branch completely when gate == 0.
2. Default adapter dropout is 0.0.
3. Adapter ablation settings can be supplied through environment variables.
4. Adds a train-mode identity test.

Environment variables:
- ADAPTER_RANK
- ADAPTER_ALPHA_MAX
- ADAPTER_DROPOUT
- ADAPTER_MAX_RESIDUAL_RATIO
- ADAPTER_GATE_TAU
- ADAPTER_GATE_START_ROUND
- ADAPTER_GATE_MIN_SCALE
