import csv, numpy as np

pred = {int(r["id"]): r for r in csv.DictReader(open("damage_buildings.csv"))}
mine = {int(r["id"]): r["my_label"] for r in csv.DictReader(open("my_labels.csv"))}

order = ["intact", "damaged", "destroyed"]
rows = [(i, mine[i], pred[i]["label"], float(pred[i]["score"]), pred[i]["clean_shape"] == "True")
        for i in mine if i in pred and mine[i] in order]
print("buildings compared:", len(rows))

def report(name, sub):
    if not sub:
        return
    acc = np.mean([m == p for _, m, p, _, _ in sub])
    off1 = np.mean([abs(order.index(m) - order.index(p)) <= 1 for _, m, p, _, _ in sub])
    print("\n%s (n=%d): exact %.0f%%, within one level %.0f%%" % (name, len(sub), 100 * acc, 100 * off1))
    print("rows = my label, columns = method:  intact damaged destroyed")
    for m in order:
        cnt = [sum(1 for _, a, p, _, _ in sub if a == m and p == q) for q in order]
        print("  %-10s %7d %7d %9d" % (m, *cnt))

report("ALL", rows)
report("CLEAN SHAPES ONLY", [r for r in rows if r[4]])

print("\nmean score by my label:")
for m in order:
    s = [r[3] for r in rows if r[1] == m]
    if s:
        print("  %-10s n=%2d  mean %.1f  range %.1f to %.1f" % (m, len(s), np.mean(s), min(s), max(s)))

# best cutoffs on these labels (for information only: 40 labels is small, so this overfits)
best = []
for t1 in range(0, 60):
    for t2 in range(t1 + 1, 100):
        pr = ["intact" if r[3] < t1 else "damaged" if r[3] < t2 else "destroyed" for r in rows]
        best.append((np.mean([p == r[1] for p, r in zip(pr, rows)]), t1, t2))
best.sort(reverse=True)
print("\ncurrent cutoffs (20, 33) accuracy: %.0f%%" % (100 * np.mean(
    [("intact" if r[3] < 20 else "damaged" if r[3] < 33 else "destroyed") == r[1] for r in rows])))
print("top cutoff pairs on your labels:")
for a, t1, t2 in best[:5]:
    print("  T1=%d T2=%d  accuracy %.0f%%" % (t1, t2, 100 * a))

print("\ndisagreements by 2 levels (intact vs destroyed):")
for i, m, p, s, c in rows:
    if abs(order.index(m) - order.index(p)) == 2:
        print("  id %d: you=%s method=%s score=%.1f clean=%s" % (i, m, p, s, c))