# Data

* `experiments_template.csv`: template for YOUR OWN LC50 runs (used by `scripts/suggest_next.py`).
* `literature_lc50.csv`: sintering-relevant numbers transcribed by hand from published La2Ce2O7 papers.
  Every row carries its `source` key and a `density_flag` (`reported` / `approx` / `lower_bound`).

| source key | paper |
|---|---|
| Sanjuan2024_BSECV | Sanjuan, Merino, Lakshya, Chowdhury, Bol. Soc. Esp. Ceram. Vidr. 63 (2024) 318 |
| Lakshya2023_TCA | Lakshya, Sarkar, Ali, Chowdhury, Thermochim. Acta 721 (2023) 179431 |
| Lakshya2022_MatLett | Lakshya, Kumar, Kumar, Chowdhury, Mater. Lett. 314 (2022) 131858 |
| Jha2023_JMR | Jha, Lakshya, Chowdhury, J. Mater. Res. 38 (2023) 4726 |
| Wang2012_IJRMHM | Wang et al., Int. J. Refract. Met. Hard Mater. 31 (2012) 242 |

Caveats: values are from text/tables only (nothing digitised from figures); `lower_bound` means the paper
says ">98%"; the hot-press dwell of 2 min is stored as 0.033 h; verify against the originals before citing.
The other uploaded papers (Singh 2016, Singh 2018, Khademinia 2015, Talanov 2025) contain no
sintering-parameter series, so they are not in the table.
