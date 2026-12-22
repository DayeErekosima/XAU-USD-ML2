# NEXT_CANDLE_AI

Universal, high-dimensional (~80 causal features) **Next-Candle Deep Time-Series Forecasting System** for human trade review (`XAU_USD`, `GBP_JPY`, `EUR_USD` across `4h` and `15m`).

- **Architecture:** ~5.3M-parameter `TemporalTransformerNet` (Gated Residual Projection + Multi-Scale Causal Dilated TCN + 6-Layer Pre-LN Transformer Encoder + Multi-Task Next-Candle Head).
- **Training:** Ready-to-run Google Colab GPU notebook (`notebooks/Colab_NextCandle_Transformer_5M.ipynb`) with auto T4/L4/A100 detection.
- **Full Guide:** see [HOW_TO_USE.md](HOW_TO_USE.md).
