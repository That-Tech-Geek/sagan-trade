import argparse
from pathlib import Path
import sys

INTEGRATION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(INTEGRATION_DIR))

from core.orchestrator import Orchestrator

def main():
    parser = argparse.ArgumentParser(description="WQB Submission System")
    parser.add_argument("--dry-run", action="store_true", help="Run in dry-run mode (mock API calls)")
    args = parser.parse_args()

    print("Initializing WQB Submission System...")
    if args.dry_run:
        print("[DRY RUN MODE ENABLED] - API calls will be mocked.")
    
    credentials_file = INTEGRATION_DIR / "credentials.json"
    if not args.dry_run and not credentials_file.is_file():
        print(f"ERROR: credentials file not found at {credentials_file}.")
        print("Copy credentials.json.example to credentials.json and configure it locally.")
        sys.exit(1)
        
    try:
        orchestrator = Orchestrator(dry_run=args.dry_run)
        
        # If dry-run, we probably only want to run one loop to test the logic
        if args.dry_run:
            import asyncio
            print("\n--- Performing a single dry-run batch ---")
            asyncio.run(orchestrator.run_batch())
            print("Dry run completed successfully.")
        else:
            # 3 hours = 10800 seconds
            orchestrator.start_loop(timeout_seconds=10800)
    except Exception as e:
        print(f"Fatal error encountered: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
