import subprocess

QUERY = '(prabowo OR pemerintah OR dpr) lang:id -is:retweet'

def run():
    subprocess.check_call([
        "python", "-m", "xsentinel.cli", "fetch",
        "--query", QUERY,
        "--max", "800",
        "--out", "data/raw.parquet"
    ])
    subprocess.check_call([
        "python", "-m", "xsentinel.cli", "analyze",
        "--in", "data/raw.parquet",
        "--outdir", "data/out"
    ])

if __name__ == "__main__":
    run()
