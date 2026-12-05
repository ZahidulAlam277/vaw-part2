# Feature dictionary (generated from src/config.py::VARIABLE_SPEC)

| feature | group | source | recode | scale | direction | label |
|---|---|---|---|---|---|---|
| p_q28 | P | Q28 | 5-x | 1-4 | agree = patriarchal (reversed) | When a mother works for pay, the children suffer |
| p_q29 | P | Q29 | 5-x | 1-4 | agree = patriarchal (reversed) | Men make better political leaders than women |
| p_q30 | P | Q30 | 5-x | 1-4 | agree = patriarchal (reversed) | University more important for a boy than a girl |
| p_q31 | P | Q31 | 5-x | 1-4 | agree = patriarchal (reversed) | Men make better business executives than women |
| p_q32 | P | Q32 | 5-x | 1-4 | agree = traditional; flip decided from item-total corr (03) | Being a housewife is just as fulfilling as working for pay |
| p_q33 | P | Q33 | 6-x | 1-5 | agree = patriarchal (reversed) | When jobs are scarce, men have more right to a job |
| p_q189 | P | Q189 | as-is | 1-10 | higher = wife-beating more justifiable | Justifiable: man beating his wife |
| r_q164 | R | Q164 | as-is | 1-10 | higher = more religious | Importance of God in your life |
| r_q171 | R | Q171 | 8-x | 1-7 | higher = more frequent attendance (reversed) | Attendance at religious services |
| r_q172 | R | Q172 | 9-x | 1-8 | higher = more frequent prayer (reversed) | How often do you pray |
| r_q173 | R | Q173 | religious-01 | 0-1 | 1 = religious person (NaN preserved for missing) | Self-described religious person |
| (excluded) | R | Q174 | exclude | 1-2 | orientation item, not religiosity strength | Meaning of religion (EXCLUDED) |
| j_q69 | J | Q69 | 5-x | 1-4 | higher = more trust (reversed) | Confidence: the police |
| j_q70 | J | Q70 | 5-x | 1-4 | higher = more trust (reversed) | Confidence: the courts |
| j_q71 | J | Q71 | 5-x | 1-4 | higher = more trust (reversed) | Confidence: the government |
| e_q50 | E | Q50 | as-is | 1-10 | higher = more satisfied | Satisfaction with financial situation |
| e_q287 | E | Q287 | 6-x | 1-5 | higher = higher subjective class (reversed) | Subjective social class |
| e_q288 | E | Q288 | as-is | 1-10 | higher = higher income decile | Income decile |
| log_gdp | E | GDPpercap1 | log | country-level | higher = richer; 0 = missing -> NaN | GDP per capita PPP (World Bank 2019) -> log_gdp |
| gini | E | giniWB | as-is | country-level | higher = more unequal; 0 = missing -> NaN | GINI index (World Bank) -> gini |
| v_q190 | V | Q190 | as-is | 1-10 | higher = more acceptable | Justifiable: parents beating children |
| v_q191 | V | Q191 | as-is | 1-10 | higher = more acceptable | Justifiable: violence against other people |
| m_q260 | meta | Q260 | as-is | 1-2 | 1=male 2=female (sensitivity only) | Sex of respondent |
| religiosity_index | R | r_q164 + r_q171 + r_q172 + r_q173 | mean of country z-scores | z-composite | higher = more of the construct | religiosity_index |
| patriarchy_index | P | p_q28 + p_q29 + p_q30 + p_q31 + p_q32 + p_q33 + p_q189 | mean of country z-scores | z-composite | higher = more of the construct | patriarchy_index |
| trust_index | T | j_q69 + j_q70 | mean of country z-scores | z-composite | higher = more of the construct | trust_index |
| violence_index | V | v_q190 + v_q191 | mean of country z-scores | z-composite | higher = more of the construct | violence_index |
| survey_year | meta | A_YEAR | median per country | year | later = more recent survey | Survey year |
| n_resp | meta | count | respondents per country | count | n/a | Number of respondents |
