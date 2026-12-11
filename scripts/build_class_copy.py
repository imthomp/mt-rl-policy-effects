"""Write paper/grpo_audit_acl/main_class.tex: the ACL draft, de-anonymized and without line numbers, for CS 401R.

The ACL submission source (main.tex) is not changed; the class copy is a build artifact (gitignored).
"""
from pathlib import Path

d = Path(__file__).resolve().parents[1] / "paper/grpo_audit_acl"
s = (d / "main.tex").read_text()
for old, new in ((r"\usepackage[review]{acl}", r"\usepackage[final]{acl}"),
                 (r"\author{Anonymous ACL submission}", r"\author{Isaac M. Thompson \\ Brigham Young University}")):
    if old not in s:
        raise SystemExit(f"expected {old!r} in main.tex")
    s = s.replace(old, new, 1)
(d / "main_class.tex").write_text(s)
print("wrote", d / "main_class.tex")
