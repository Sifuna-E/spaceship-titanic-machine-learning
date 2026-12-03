# Exploratory Data Analysis Findings

Source: `data/train.csv`, 8,693 rows.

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

## Age and transportation

Age bands use the right-closed intervals `(-inf, 12]`, `(12, 18]`, `(18, 30]`, `(30, 50]`, and `(50, inf)`. Rates are calculated among passengers with a recorded age.

| Age band | Transported | Passengers | Rate |
|---|---:|---:|---:|
| 12 or younger | 564 | 806 | 69.9752% |
| 13–18 | 569 | 1,059 | 53.7299% |
| 19–30 | 1,516 | 3,238 | 46.8190% |
| 31–50 | 1,282 | 2,674 | 47.9432% |
| Over 50 | 357 | 737 | 48.4396% |
| Age missing | 90 | 179 | 50.2793% |

Passengers aged 12 or younger had the highest observed transportation rate. These are descriptive associations, not causal effects.

## Transported rates

| HomePlanet | Transported rate |
|---|---:|
| Earth | 42.3946% (1,951/4,602) |
| Europa | 65.8846% (1,404/2,131) |
| Mars | 52.3024% (920/1,759) |
| Missing | 51.2438% (103/201) |

| Cabin deck | Passengers | Transported | Transported rate |
|---|---:|---:|---:|
| A | 256 | 127 | 49.6094% |
| B | 779 | 572 | 73.4275% |
| C | 747 | 508 | 68.0054% |
| D | 478 | 207 | 43.3054% |
| E | 876 | 313 | 35.7306% |
| F | 2,794 | 1,229 | 43.9871% |
| G | 2,559 | 1,321 | 51.6217% |
| T | 5 | 1 | 20.0000% |
| Missing | 199 | 100 | 50.2513% |

Deck T has only **5 passengers (n=5)**; its 20.0000% rate is highly uncertain and should not be over-interpreted.

| Cabin side | Transported rate |
|---|---:|
| P | 45.1260% |
| S | 55.5037% |
| Missing | 50.2513% |
