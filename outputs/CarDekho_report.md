# What age and annual kilometres tell us about used-car prices

The median recorded price was **₹7.50 lakh for cars aged 0–3 years** and **₹3.00 lakh for cars aged 10–12 years**, a 60% gap. Annual kilometres had a smaller association among comparable cars. Moving from the 5,000–<10,000 to the 10,000–<15,000 km/year band corresponded to a typical difference of **₹11,000 less** across matched groups.

For an individual price estimate, the selected **XGBoost model** used the full listing and missed by **₹97,011 on average**, or **12.5% of the recorded price**, across 3,030 held-out cars. The simpler age-and-use model averaged a ₹3.64 lakh error in development cross-validation.

## How prices vary with vehicle age

| Recorded age | Listings | Median odometer | Median price | 95% interval for median |
| --- | ---: | ---: | ---: | ---: |
| 0–3 years | 2,611 | 21,000 km | ₹7.50 lakh | ₹7.35–7.75 lakh |
| 4–6 years | 4,976 | 49,000 km | ₹6.20 lakh | ₹6.00–6.25 lakh |
| 7–9 years | 2,971 | 64,532 km | ₹4.60 lakh | ₹4.50–4.70 lakh |
| 10–12 years | 1,249 | 70,000 km | ₹3.00 lakh | ₹2.90–3.15 lakh |
| 13+ years | 407 | 78,000 km | ₹1.75 lakh | ₹1.60–1.90 lakh |

![Median and middle half of recorded prices at each vehicle age](cardekho_age_price.png)

The chart shows every age with at least 50 development listings. Its shaded band spans the middle half of individual prices. The intervals in the table measure uncertainty in each median, estimated by resampling groups of similar listings 1,000 times. One lakh is ₹100,000.

**Comparing like with like.** Six-year-old cars had a median price **₹40,000 lower** than five-year-old cars across 102 groups matched on model, engine size, power, fuel, transmission and annual-use band. The older cars were cheaper in 81 groups. The comparison covers 1,619 listings across 28 car models. Resampling car models gave a 95% interval of ₹25,000–₹57,500 lower, conditional on the observed group medians. This is a difference between five- and six-year-old vehicles in this sample. Measuring a particular car’s depreciation would require its price at both ages.

<!-- pagebreak -->

## Why the annual-kilometre comparison changes

Annual use means the odometer reading divided by recorded age. A six-year-old vehicle with 60,000 km averages 10,000 km/year. The median in the development sample was **8,400 km/year**. The middle half ranged from 5,823 to 12,039 km/year across 12,211 cars with positive recorded age.

| Lifetime average use | Listings | Median recorded price |
| --- | ---: | ---: |
| Under 5,000 km/year | 2,018 | ₹4.70 lakh |
| 5,000 to under 10,000 km/year | 5,399 | ₹5.10 lakh |
| 10,000 to under 15,000 km/year | 2,995 | ₹6.00 lakh |
| 15,000 km/year or more | 1,799 | ₹6.80 lakh |

**Across the whole sample**, the middle two usage bands differ by ₹90,000, with the higher-use group priced higher. That comparison mixes vehicles of different ages and specifications.

**Among comparable cars**, the direction reverses. We matched exact age, car name, engine size, power, fuel and transmission. In 241 groups with at least three listings in each of the two usage bands, the higher-use median was lower in 143 groups. Giving each group equal weight, the median gap was **₹11,000 lower**, and the median percentage gap was **2.2% lower**. The comparison covers 3,724 listings and 44 car models.

**A seven-year-old Maruti Swift** illustrates the difference. For the 1,248 cc diesel manual with the same recorded power, the lower-use cars had a median of **₹4.50 lakh** (21 listings). The higher-use cars had a median of **₹4.10 lakh** (23 listings). This group had the largest count in its smaller usage band.

![Price gap between the higher and lower annual-use bands before and after matching](cardekho_usage_price.png)

Resampling the 44 car models gave a 95% interval from **₹3,500 to ₹19,750 lower** for the typical matched gap. This interval holds the observed group medians fixed. Condition, trim and service history can still differ within groups. Use annual kilometres to refine a comparison between similar cars. A fixed per-kilometre price deduction would go beyond this evidence.

<!-- pagebreak -->

## Choosing a price model

We evaluated each candidate on the same five development folds. Each fold held out whole groups of similar listings. The selection metric was mean absolute error (MAE), the average size of a price miss in rupees. Among models within one standard error of the lowest MAE, we chose the simplest according to a prespecified order.

| Model and inputs | Five-fold MAE ± standard error |
| --- | ---: |
| Median price for every listing | ₹3,96,559 ± ₹5,158 |
| Ridge regression, age only | ₹3,67,138 ± ₹5,431 |
| Ridge regression, age and km/year | ₹3,63,615 ± ₹5,544 |
| Gradient boosting, age and km/year | ₹3,61,480 ± ₹5,641 |
| Ridge regression, full listing | ₹1,16,557 ± ₹4,888 |
| Random forest, full listing | ₹1,01,626 ± ₹3,216 |
| XGBoost, full listing, depth 3 | ₹1,04,911 ± ₹3,359 |
| **XGBoost, full listing, depth 5** | **₹98,584 ± ₹3,215** |
| XGBoost, full listing, depth 7 | ₹97,571 ± ₹2,889 |

**With only age and odometer available**, use the two-input ridge model for a rough starting price. It calculates km/year internally. Boosting improved validation MAE by only ₹2,135, less than one standard error. The ridge model’s ₹3.64 lakh average miss makes a precise individual valuation hard to justify.

**With a full listing**, use **XGBoost with depth 5**. Depth 7 had the lowest mean error, but the shallower model came within ₹1,013 of it and met the ₹1,00,460 selection cutoff. Its validation error was about 73% lower than the two-input ridge model. It uses brand, model, age, odometer, annual use, fuel, transmission, fuel economy, engine size, power, seats and seller type.

**Price scale check.** The candidate models above fit log price and convert predictions back to rupees before scoring. A matched five-fold comparison of depth-5 XGBoost found **₹98,584 MAE and 12.65% mean absolute percentage error** for log price, versus **₹1,01,347 and 13.49%** when fitting raw rupees. For cars above ₹20 lakh, the development MAEs were **₹6,14,351 with log price** and **₹6,14,091 with raw rupees**. The log transform helped overall error but did not reduce the expensive-car error in this comparison. All percentage errors divide each absolute miss by that car's recorded price before averaging.

**Final test.** On 3,030 held-out listings the selected log-price model averaged **₹97,011 absolute error** and **12.5% mean absolute percentage error**. A 95% interval for the rupee average was ₹90,004–₹1,04,491 from 2,000 resamples of held-out groups. Half the predictions came within **₹53,276** of the recorded price. Larger misses raised the root mean squared error to ₹2.12 lakh. Test R² was 0.937.

| Recorded test price | Listings | Mean absolute error | Mean absolute percentage error |
| --- | ---: | ---: | ---: |
| Up to ₹5 lakh | 1,273 | ₹46,757 | 14.6% |
| Above ₹5 lakh to ₹10 lakh | 1,228 | ₹70,644 | 10.2% |
| Above ₹10 lakh to ₹20 lakh | 358 | ₹1,71,636 | 12.5% |
| Above ₹20 lakh | 171 | ₹5,04,245 | 14.1% |

For the highest-priced group, the model also underpredicted by ₹1.60 lakh on average. An expensive vehicle warrants a closer comparison with similar listings.

<!-- pagebreak -->

## Data and scope

The source was `cardekho_imputated.csv`, matching the [CarDekho Used Car Dataset on Kaggle](https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data), with 15,411 records and 14 columns including an export index. We removed 167 exact duplicate records after ignoring that index. The remaining **15,244 listings** included 32 brands and 121 car names. In the 12,214 development listings, the median car was six years old, the median odometer was 50,000 km and the median selling price was ₹5.55 lakh.

**What the records establish.** The target is the value in `selling_price`. We interpret the currency as Indian rupees. The file has no listing date, location, vehicle identifier, transaction confirmation or upstream imputation history. It cannot establish present-day prices or how much a buyer ultimately paid. Reported uncertainty describes variation within this dataset.

**Annual use and unusual readings.** Four deduplicated listings have age zero, including three in development. Their annual use is undefined. They remain in the age summaries and modelling, with missing numerical inputs filled using training-fold medians. Two seat counts of zero were treated as missing. Two odometers exceed one million kilometres. We kept the recorded distances, used medians for the descriptive comparisons and scored prediction errors in rupees. Age is recorded in whole years, which makes the annual rate especially approximate for young vehicles.

**Validation.** The test partition held 3,030 rows from 2,051 groups. Development held 12,214 rows from 8,203 other groups. Grouping used car name, whole-year age and odometer rounded to the nearest 1,000 km. This reduces overlap from similar or repeated listings. A vehicle relisted outside the same bucket could still appear on both sides. Encoders, imputers and scalers learned from training rows only. The winning full model was refitted on development data and evaluated once on the test set.

**Development diagnostics.** On the same 2,443 validation listings, error decreased from ₹1.15 lakh to ₹94,305 as the training sample grew from 2,383 to 9,771 listings. Shuffling vehicle identity and specifications together increased MAE by ₹4.77 lakh. Shuffling age and odometer together increased it by ₹2.14 lakh. Both sets of information contributed to the fitted model’s predictions.

![Development error by number of training rows and boosting rounds](cardekho_model_diagnostics.png)

**Using the estimate.** Start with the car model and specifications, then compare similar ages and annual use. For a current valuation, collect recent dated local listings or confirmed sales and check how well the historical model performs on them.
