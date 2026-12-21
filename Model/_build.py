import re
import nbformat as nbf

text = open("Model/_cells.txt", encoding="utf-8").read().replace("\r\n", "\n")
parts = re.split(r"^#%% (md|code)\n", text, flags=re.M)
nb = nbf.v4.new_notebook()
cells = []
for kind, body in zip(parts[1::2], parts[2::2]):
    body = body.strip("\n")
    cells.append(nbf.v4.new_markdown_cell(body) if kind == "md" else nbf.v4.new_code_cell(body))
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, "Model/Student_Depression_Risk_Model.ipynb")
print(len(cells))
