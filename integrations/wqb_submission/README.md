# WorldQuant Brain submission integration

This is an optional integration and is not part of the `sagan-trade` PyPI package.

## Configure credentials locally

Copy the example file and populate it locally:

**Windows PowerShell**
```powershell
Copy-Item credentials.json.example credentials.json
```

**macOS/Linux**
```bash
cp credentials.json.example credentials.json
```

Keep `credentials.json` local. It is ignored by Git and excluded from source distributions. The file may contain an account email, password, and session cookie; never paste it into issues, pull requests, logs, or chat.

## Run

From the repository root:

```bash
python integrations/wqb_submission/main.py --dry-run
```

Use the live mode only after configuring credentials and reviewing the integration's API behaviour and submission criteria.
