# Project Scope
The end goal of this system is to create an item that can:
- Detect arryhtmia
- Classify the type of arrhythmia with some level of confidence
- Be implementable on a less than ZedBoard scale chip
- Operate on less than 12 leads. The lower the better

# Directory Structure
Self explanatory
```bash
.
├── LICENSE
├── PLAN.md
├── README.md
├── data
├── datasets
├── docs
├── python-training
└── rtl-implementation
```

# Rules of Working
Minor features may be pushed and pulled using standard
```bash
git add .
git commit -m "<YOUR_COMMENT>"
git push
```

Major changes, such as to the architecture, operation of the RTL, and so on require branching.
```bash
git branch <FEATURE_NAME>
git checkout <FEATURE_NAME>
<// Make Changes //>
git add .
git commit -m "<YOUR_COMMENT>"
git push
```

Once pushed, and your changes are good, run a merge
```bash
git checkout main
git merge <FEATURE_NAME>
```
and fix violations

