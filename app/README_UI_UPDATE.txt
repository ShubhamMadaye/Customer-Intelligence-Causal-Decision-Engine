CUSTOMER INTELLIGENCE UI UPDATE

This update applies a dark executive dashboard style inspired by the supplied reference image.

Included files:
- Home.py
- utils.py
- pages/01 through pages/10

Main visual changes:
- Dark charcoal application canvas and near-black sidebar
- Muted gray typography with restrained teal accent
- Consistent rounded dark metric and content cards
- Three KPI cards at the top of the Executive Intelligence page
- Large policy-profit comparison chart beneath the KPI row
- Two lower analytical panels for customer opportunities and treatment-effect heterogeneity
- Scenario planner and prioritized business actions below

Data integrity notes:
- The Hillstrom dataset does not provide a dated revenue series or retention history suitable for the CRM-style sample chart, so the dashboard uses policy-profit comparison instead of inventing revenue-over-time or retention metrics.
- The KPIs are calculated from the existing held-out IPW policy evaluator.
- Scenario planner values remain explicitly labelled as model-based projections.

Apply:
1. Back up your current Home.py, utils.py and pages folder.
2. Extract this archive into the project root and replace matching files.
3. Run: python -m streamlit run Home.py

Validation:
- Python syntax compilation passed for all included .py files.
- Full application/integration tests were not run because the source package, configuration, dataset and tests were not included in the pages archive.
