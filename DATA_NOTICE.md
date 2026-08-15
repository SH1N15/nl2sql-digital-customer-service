# Data Notice

`datasets/catalog_demo/` contains synthetic smartphone and tablet records for
testing the offline catalog-update workflow. Product names, specifications,
prices, and inventory values are fictional demonstration data.

`artifacts/data/competition.sqlite3` is the runtime filename of the prepared
sample product catalog, retained for compatibility with the application code.
`artifacts/data/schema_catalog.json` contains its schema, aliases, and grounded
matching metadata.

No personal customer records, credentials, conversations, orders, or private
production catalog data are included. Before redistributing a replacement
catalog, verify that you have permission to publish every source record and
field. Keep private business data outside Git and provide it to the offline
catalog-update command through a protected local path.
