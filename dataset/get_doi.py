import pandas as pd
from chembl_webresource_client.new_client import new_client

client = new_client.document

data = pd.read_csv("dataset/CHEMBL data.csv", index_col=0)
doc_ids = data.document_chembl_id.unique()

doc_data = client.filter(document_chembl_id__in = doc_ids.tolist())
doc_data = pd.DataFrame.from_records(doc_data).drop_duplicates(subset="document_chembl_id")

index = data.index.copy()

data = pd.merge(
    data,
    doc_data[["document_chembl_id", "authors", "doi", "pubmed_id", "journal", "volume", "year", "issue", "first_page", "last_page"]],
    on="document_chembl_id")

data.index = index
data.to_csv("dataset/CHEMBL data.csv")