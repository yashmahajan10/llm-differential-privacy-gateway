"""Dataset onboarding layer: owner-authored policy, loading, and linting.

This package turns an owner's declaration (which columns are queryable, their kinds and
public-domain bounds, the privacy unit, the budget) into the trusted `engine.schema.Schema`
the DP core already consumes. It is a config/onboarding layer on top of the unchanged core;
it never relaxes any privacy property.
"""
