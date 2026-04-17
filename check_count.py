#!/usr/bin/env python3
import chromadb
import datetime

client = chromadb.PersistentClient(path=r'C:\Users\user\.mempalace\palace')
col = client.get_collection('mempalace_drawers')
count = col.count()
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Palace now has: {count} drawers")
