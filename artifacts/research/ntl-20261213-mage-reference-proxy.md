# MAGE source-disjoint author reference proxy

Publisher [MAGE](https://huggingface.co/datasets/yaful/MAGE/tree/342663f0a2b775455c023f5d36a1341ff0ec5402), Apache-2.0 metadata. Public valid.csv SHA256 005e200957a4da551c8ac37079f43811db9c32f5141e3bdabb1caa257588691f. The authors encode generator identity in src. These are publisher labels, including bare model sizes, with no independent exact served-version attestations. Restrict to continuation, eight labels common to six sources and exact deduplication after fixed clipping.

Frozen code 9199ad6. Fit char+word SVC on hswag/xsum (560), reference centroids cmv/wp (320), test sci_gen/yelp (280 each). A fixed argmax. B adds .50 cosine reference similarity for A's top two classes. C uses identical references with labels seeded-shuffled within each reference source. Keep at +.02 BA versus both A and C pooled, with per-source loss no greater than .01 against A.

CPU run 24634 exited 0 in 3.895 seconds: `timeout 120 python scripts/ntl_mage_reference_proxy.py /tmp/ntl-mage-valid.csv`. A/B/C pooled .287500/.278571/.283929. SciGen all .2500, 0 rescues and 0 regressions for B vs A. Yelp .3250/.307143/.317857, 0 rescues and 5 regressions. STOP. Local source-disjoint proxy measured on these publisher sources, not official NTL validation. No follow-up or dataset export.
