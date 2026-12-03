"""两个进程池（sweep 正序、sweep2 倒序）合计完成的网格–情境组数。"""
import json
g = json.load(open('sample-grids-120.json'))['grid_ids']
want = {(a, s) for a in g for s in ['A-HPC', 'A-CLD', 'B-SAI', 'C-SAI', 'D-SAI', 'B-TRN', 'C-TRN', 'D-TRN', 'B-INF', 'C-INF', 'D-INF']}
done = set()
for f in ['sweep/runs.jsonl', 'sweep2/runs.jsonl']:
    try:
        for line in open(f, encoding='utf-8'):
            i = line.find('"scenario": "')
            j = line.find('"grid_id": "')
            done.add((line[j + 12:line.index('"', j + 12)], line[i + 13:line.index('"', i + 13)]))
    except FileNotFoundError:
        pass
print(len(want & done), len(want))
