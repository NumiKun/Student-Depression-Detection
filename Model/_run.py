import sys
import nbformat
from nbclient import NotebookClient

path = "Student_Depression_Risk_Model.ipynb"
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=3000, kernel_name="python3", resources={"metadata": {"path": "."}})
try:
    client.execute()
finally:
    nbformat.write(nb, path)
print(sys.version)
