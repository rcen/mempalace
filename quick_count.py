#!/usr/bin/env python3
import chromadb
client = chromadb.PersistentClient(path=r'C:\Users\user\.mempalace\palace')
col = client.get_collection('mempalace_drawers')
print(f"Palace drawers: {col.count()}")
