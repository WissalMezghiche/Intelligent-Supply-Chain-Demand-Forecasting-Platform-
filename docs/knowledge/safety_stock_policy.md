# Sample safety-stock policy

This document is a sample policy for the fictional company Helios Retail Europe.
It is not a live corporate policy.

Safety stock uses a constant lead time:

safety stock = Z x daily demand standard deviation x square root of lead time in days.

The default Z is 1.65. Lead time is the supplier average lead time. Daily demand
standard deviation is the sample standard deviation over the latest 56 observed days.

The formula assumes independent daily demand and a lead time that does not vary.
It is a planning input, not a guaranteed service level.
