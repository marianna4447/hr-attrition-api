import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests

cases = list(json.loads(Path("test_requests.json").read_text(encoding="utf-8")).values())
session = requests.Session()

for url in ["predict", "explain"]:
    times, errors = [], 0
    for i in range(100):
        start = time.perf_counter()
        r = session.post(f"http://127.0.0.1:8000/{url}", json=cases[i % len(cases)], timeout=10)
        times.append((time.perf_counter() - start) * 1000)
        errors += r.status_code != 200
    print(f"/{url}: запросов 100, ошибок {errors}")
    print(f"  среднее {np.mean(times):.1f} мс | мин {min(times):.1f} | макс {max(times):.1f} | P95 {np.percentile(times, 95):.1f}")
    plt.plot(times, label="/" + url)

plt.xlabel("Номер запроса")
plt.ylabel("Время ответа, мс")
plt.legend()
plt.savefig("load_test_results.png", dpi=120)
plt.show()
