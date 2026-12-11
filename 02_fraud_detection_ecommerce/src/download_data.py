import time
from pathlib import Path
import requests

URL = "https://hf-mirror.com/datasets/tripathyShaswata/ledgerfm-demo-sparkov/resolve/main/sparkov.parquet"
OUT_PATH = Path(r"D:\Projects\金融风控\02_fraud_detection_ecommerce\data\raw\sparkov.parquet")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def download_with_resume(url: str, out_path: Path, max_retries: int = 20):
    session = requests.Session()
    total_size = None
    for attempt in range(1, max_retries + 1):
        downloaded = out_path.stat().st_size if out_path.exists() else 0
        if total_size is not None and downloaded >= total_size:
            print(f"Download complete: {out_path} ({downloaded / 1024 / 1024:.2f} MB)")
            return
        headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                if r.status_code == 416:
                    print(f"Already complete: {out_path} ({downloaded / 1024 / 1024:.2f} MB)")
                    return
                r.raise_for_status()
                if total_size is None:
                    cr = r.headers.get("Content-Range")
                    total_size = int(cr.split("/")[-1]) if (cr and "/" in cr) else int(r.headers.get("Content-Length", 0)) + downloaded
                    print(f"Target size: {total_size / 1024 / 1024:.2f} MB (resuming from {downloaded / 1024 / 1024:.2f} MB)")
                mode = "ab" if downloaded > 0 and r.status_code == 206 else "wb"
                if mode == "wb":
                    downloaded = 0
                last_print = time.time()
                with open(out_path, mode) as f:
                    for chunk in r.iter_content(chunk_size=262144):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if time.time() - last_print >= 10:
                                print(f"  {downloaded / 1024 / 1024:.1f} / {total_size / 1024 / 1024:.1f} MB ({downloaded*100/total_size:.1f}%)", flush=True)
                                last_print = time.time()
            if total_size and downloaded >= total_size:
                print(f"Download complete! {out_path} ({downloaded / 1024 / 1024:.2f} MB)")
                return
        except Exception as e:
            print(f"[Attempt {attempt}/{max_retries}] Interrupted: {e}. Retrying in 3s...", flush=True)
            time.sleep(3)
    raise RuntimeError("Failed after max retries")


if __name__ == "__main__":
    download_with_resume(URL, OUT_PATH)
