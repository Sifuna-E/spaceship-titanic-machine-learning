# Exploratory Data Analysis Findings

Source: `Data/train.csv`, 8,693 rows.

## CryoSleep

- `CryoSleep=True`: 2,483 transported of 3,037 — **81.7583%**.
- `CryoSleep=False`: 1,789 transported of 5,439 — **32.8921%**.
- All 3,037 `CryoSleep=True` passengers had no positive value in `RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, or `VRDeck`.
- 4,921 of 5,439 `CryoSleep=False` passengers had at least one positive spending value.

## Missing values

| Column | Missing count | Missing percentage |
|---|---:|---:|
| CryoSleep | 217 | 2.4963% |
| ShoppingMall | 208 | 2.3927% |
| VIP | 203 | 2.3352% |
| HomePlanet | 201 | 2.3122% |
| Name | 200 | 2.3007% |
| Cabin | 199 | 2.2892% |
| VRDeck | 188 | 2.1627% |
| FoodCourt | 183 | 2.1051% |
| Spa | 183 | 2.1051% |
| Destination | 182 | 2.0936% |
| RoomService | 181 | 2.0821% |
| Age | 179 | 2.0591% |

## Spending distributions

| Column | Skewness (non-missing) | Skewness (zero-filled) | Zero count | Zero percentage |
|---|---:|---:|---:|---:|
| RoomService | 6.333014 | 6.397766 | 5,758 | 66.2372% |
| FoodCourt | 7.102228 | 7.177515 | 5,639 | 64.8683% |
| ShoppingMall | 12.627562 | 12.763842 | 5,795 | 66.6628% |
| Spa | 7.636020 | 7.716450 | 5,507 | 63.3498% |
| VRDeck | 7.819732 | 7.904554 | 5,683 | 65.3744% |

All five variables are strongly right-skewed and zero-inflated.

## Transported rates

| HomePlanet | Transported rate |
|---|---:|
| Earth | 42.3946% (1,951/4,602) |
| Europa | 65.8846% (1,404/2,131) |
| Mars | 52.3024% (920/1,759) |
| Missing | 51.2438% (103/201) |

| Cabin deck | Transported rate |
|---|---:|
| A | 49.6094% |
| B | 73.4275% |
| C | 68.0054% |
| D | 43.3054% |
| E | 35.7306% |
| F | 43.9785% |
| G | 51.6217% |
| T | 20.0000% |
| Missing | 50.2513% |

| Cabin side | Transported rate |
|---|---:|
| P | 45.1260% |
| S | 55.5037% |
| Missing | 50.2513% |
