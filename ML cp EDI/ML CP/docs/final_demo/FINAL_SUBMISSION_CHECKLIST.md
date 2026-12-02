# Final Submission Checklist

| Deliverable | Included | Notes |
|---|---|---|
| README and project walkthrough | Yes | Existing project documentation |
| Final project report | Yes | Updated to distinguish retrieval from fine-tuning |
| Architecture diagram | Yes | `figures/system_architecture.png` |
| Pipeline flowchart | Yes | `figures/pipeline_flowchart.png` |
| Dataset statistics / experiment plots | Yes | Baseline, dataset scaling, filtering and OOD plots |
| Recorded live demonstration video | No | A presenter-ready live demo script is included instead |
| Execution evidence images | Yes | Captured command output images under `reports/demo_evidence/screenshots/` |
| PPT presentation | Yes | `ML_CP_Final_Project_Demo.pptx` |
| Limitations and future scope | Yes | Included in report and presentation |

## Verification status

- Offline generation command: completed successfully; 300 generated, 300 accepted.
- Ablation command: completed successfully; 300 source trajectories and 50 benchmark tasks.
- Unit tests: 50 run, 49 passed, 1 failed. Failure: `test_run_ood_evaluation` expected robustness score >= 0.6; actual score was 0.2.
- Live LLM API call: not run; API credentials/provider access were not supplied.
- LoRA fine-tuning: not run; optional training dependencies/model download/training execution are not verified.

## Before submission

1. Run the full project from a clean environment on the presentation laptop.
2. Resolve or explicitly disclose the OOD test failure.
3. If claiming live LLM generation, execute it and preserve provider logs/usage data.
4. If claiming fine-tuning, run training and base/adapter evaluation and include actual output JSON files.
5. Ask the instructor whether a recorded demo video is required; the current package includes a live demo script, not a video.
