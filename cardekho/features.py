"""Stable feature functions used by fitted model artifacts."""

def listing_features(frame):
    frame = frame.copy()
    frame["km_per_year"] = frame.km_driven.div(frame.vehicle_age.where(frame.vehicle_age > 0))
    if "seats" in frame:
        frame["seats"] = frame.seats.where(frame.seats > 0)
    return frame
