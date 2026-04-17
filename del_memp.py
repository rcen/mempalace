import os, argparse, chromadb

ap = argparse.ArgumentParser()
ap.add_argument("--palace", default=os.path.expanduser("~/.mempalace"))
ap.add_argument("--apply", action="store_true")
args = ap.parse_args()

client = chromadb.PersistentClient(path=args.palace)
collections = ("mempalace_drawers", "mempalace_closets")
batch = 2000
delete_batch = 500
plan = []

for name in collections:
    try:
        col = client.get_collection(name)
    except Exception:
        continue

    total = col.count()
    stale_ids = []

    for offset in range(0, total, batch):
        r = col.get(limit=batch, offset=offset, include=["metadatas"])
        ids = r.get("ids", [])
        metas = r.get("metadatas", [])
        for _id, meta in zip(ids, metas):
            source_file = (meta or {}).get("source_file")
            if source_file and not os.path.exists(source_file):
                stale_ids.append(_id)

    plan.append((name, col, stale_ids, total))
    print(f"{name}: total={total}, stale_missing_source_file={len(stale_ids)}")

total_stale = sum(len(x[2]) for x in plan)
print(f"\nTotal stale entries: {total_stale}")

if not args.apply:
    print("Dry run only. Re-run with --apply to delete.")
    raise SystemExit(0)

deleted = 0
for name, col, stale_ids, _ in plan:
    for i in range(0, len(stale_ids), delete_batch):
        chunk = stale_ids[i:i+delete_batch]
        col.delete(ids=chunk)
        deleted += len(chunk)

print(f"Deleted entries: {deleted}")
