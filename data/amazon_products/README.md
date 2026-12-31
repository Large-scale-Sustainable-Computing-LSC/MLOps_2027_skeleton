# Assignment 1 (and 2) data: Amazon product photos

Binary task: **0 = Clothing, Shoes & Jewelry**, **1 = Home & Kitchen**. Images are 96 x 96 x 3 RGB product photos
(padded to a white square, aspect ratio kept). Source: Amazon Reviews 2023 (McAuley Lab), research use only.

| File                                   | Content                                                                                           |
|----------------------------------------|---------------------------------------------------------------------------------------------------|
| `amazon_products_train_x.h5`           | key `x`: (30000, 96, 96, 3) float32 — **training set; it contains problems you must find (EDA!)** |
| `amazon_products_train_y.h5`           | key `y`: (30000,) uint8 labels                                                                    |
| `amazon_products_valid_x.h5` / `_y.h5` | (5000, 96, 96, 3) uint8 / (5000,) — validation                                                    |
| `amazon_products_test_x.h5` / `_y.h5`  | (5000, 96, 96, 3) uint8 / (5000,) — test                                                          |
| `amazon_products_{split}_meta.csv`     | `index, product_id` (Amazon product id) for every image                                           |

Copy to Snellius (from your laptop):

```bash
scp amazon_products_*.h5 amazon_products_*_meta.csv <user>@snellius.surf.nl:~/<your-repo>/data/amazon_products/
```

Load lazily:

```python
import h5py
x = h5py.File("data/amazon_products/amazon_products_train_x.h5", "r")["x"]
y = h5py.File("data/amazon_products/amazon_products_train_y.h5", "r")["y"]
print(x.shape, x.dtype, int(y[0]))
```