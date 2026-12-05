# Assumptions — WVS Wave 7 wording and recode directions (VERIFIED)

Verified against the official codebook
`docs/WVS7_codebook_v6.pdf` (F00011055-WVS7_Codebook_Variables_report_V6.0 — same
V6.0 as the data file), pages 15-16, 25-26, 56-58, 63-64, 84, 92, 214. Confirmed by user 2026-11-11.

Recode rule: negative codes -1..-5 -> NaN. Every feature scaled so
**HIGHER = more of the construct** (more patriarchal / more religious / more trusting).

## P — Patriarchal norms
| Var | Question (codebook) | Scale | Recode |
|---|---|---|---|
| Q28 | "When a mother works for pay, the children suffer" | 1=Agree strongly .. 4=Strongly disagree | 5−x |
| Q29 | "On the whole, men make better political leaders than women do" | same | 5−x |
| Q30 | "A university education is more important for a boy than for a girl" | same | 5−x |
| Q31 | "On the whole, men make better business executives than women do" | same | 5−x |
| Q32 | "Being a housewife is just as fulfilling as working for pay" | same | 5−x (agree = traditional); direction double-checked via item-total correlation in 03 |
| Q33 | "When jobs are scarce, men should have more right to a job than women" | 1=Agree strongly .. 5=Disagree strongly | 6−x |
| Q33_3 | 3-point alternate of the SAME Q33 question | 1=Agree,2=Disagree,3=Neither | EXCLUDED (duplicate of Q33) |

## R — Religiosity
| Var | Question | Scale | Recode |
|---|---|---|---|
| Q164 | "How important is God in your life?" | 1=Not at all .. 10=Very important | AS-IS (no reversal) |
| Q171 | "How often attend religious services?" | 1=More than once a week .. 7=Never | 8−x |
| Q172 | "How often do you pray?" | 1=Several times a day .. 8=Never | 9−x |
| Q173 | "Would you say you are: religious person / not / atheist" | 1/2/3 | % religious + 1=religious,0=other |
| Q174 | "Meaning of religion: follow norms/ceremonies vs do good to others" | 1/2 | EXCLUDED (orientation, not religiosity strength) |

## J — Institutional trust
| Var | Question | Scale | Recode |
|---|---|---|---|
| Q69 | Confidence: the police | 1=A great deal .. 4=None at all | 5−x |
| Q70 | Confidence: the courts | same | 5−x |
| Q71 | Confidence: the government | same | 5−x (optional extra) |

## E — Economic
| Var | Source (codebook) | Recode |
|---|---|---|
| log_gdp | GDPpercap1 = GDP/capita PPP current int'l $ (World Bank 2019); 0=missing | 0->NaN, ln(x) |
| gini | giniWB = GINI index (WB 2012-2019); 0=missing; valid 52/66 countries | as-is, 0->NaN |
| fin_sat | Q50 satisfaction with financial situation 1-10 | as-is |
| income | Q288 income decile 1=lowest .. 10=highest | as-is |
| class | Q287 subjective class 1=Upper .. 5=Lower | 6−x (higher = higher class) |

## V — Violence acceptance (sensitivity only)
| Var | Question | Recode |
|---|---|---|
| Q189 | Justifiable: man beat his wife, 1=Never .. 10=Always | as-is |
| Q190 | Justifiable: parents beating children | as-is |
| Q191 | Justifiable: violence against other people | as-is |

## Demographics
Q260 sex 1=Male 2=Female (sensitivity only); Q262 age in years.
