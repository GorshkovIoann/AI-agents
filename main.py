from src.config import Config
from src.pipeline import Orchestrator


def main():
    cfg = Config()
    orch = Orchestrator(cfg)
    result = orch.run()

    print("Done.")
    print(f"Submission written to: {result['submission_path']}")
    print(f"Report written to: {result['report_path']}")
    print("\nBest model:", result["metrics"]["best_model"])
    print(f"Best CV MSE: {result['metrics']['best_cv_mse']:.6f}")


if __name__ == "__main__":
    main()
