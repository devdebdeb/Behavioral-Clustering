RFM Project Context: "The Behavioral Revolution"

Date: December 28, 2025 Role: RFM Project Guardian Status: Phase II (Code Structure) Complete; Phase III (Data Strategy) In Progress.
1. Project Objective

Original Goal: Standard RFM Segmentation (Recency, Frequency, Monetary). Pivoted Goal: "Behavioral DNA" Segmentation.

    Why: A simple RFM model resulted in a "2-Cluster Trap" (Whales vs. Everyone) due to the Power Law distribution of financial data.

    New Objective: Cluster users by Habit (What/When/How they buy) rather than just Magnitude (How much), to enable "Revolutionary Investment" strategies (Personalized Promos vs. Bulk Discounts).

2. Architecture & Compliance

The project enforces the "All-or-Nothing" Safety Standard (12 Rules).

    Structure:

        src/: Contains all code modules.

        data/: Contains raw CSVs (Read-only ).

        .env: Located in src/ (Rule 3).

    Modules:

        config.py: Centralized configuration (Rule 3).

        data_loader.py: Validates schemas and supports Smoke Tests (Rule 8, 10).

        features.py: CRITICAL. Contains the "Habit DNA" transformation logic.

        experiments.py: Runs K-Means/DBSCAN with Safety Sampling (Rule 7, 10).

        main.py: Orchestrator (Rule 1).

3. The "War Stories" (Challenges Solved)

We faced and fixed 4 critical failures today:

    The Infrastructure Crash (Memory/CPU)

        Issue: Calculating Silhouette Score and DBSCAN neighbors on 958k rows caused MemoryError: bad allocation and infinite hangs.

        Fix: Implemented Safety Sampling (limit=50k) in experiments.py for metrics and density checks.

    The "2-Cluster" Trap (Power Law)

        Issue: K-Means found only 2 clusters (99% vs 1%) because the financial gap ($10 vs $100k) dwarfed all other signals.

        Fix: Applied Log-Transformation (np.log1p) to all volume metrics in features.py to compress the variance.

    The Feature Sparsity Risk

        Issue: Adding raw COUNT_BABY columns created sparse data (mostly zeros), risking model collapse.

        Fix: Pivoted to "DNA Ratios" (e.g., share_parenting, share_weekend). If a user has 0 baby items, their share is 0.0 (dense/comparable), not a null signal.

    The Environment "Zero" Error

        Issue: Python 3.13 + Special Characters in path (Clusterização) caused compile failures.

        Fix: Sanitized path to RFM_Project and updated requirements.txt for Py3.13 compatibility.

4. Current Logic State (The "DNA" Model)

We are currently deploying the "Behavioral Dimensions" strategy. The features.py module has been updated to transform raw counts into 5 Dimensions:

    Life Stage: share_parenting (Baby+Pet), share_wellness, share_home_manager (Cooking/Clean), share_vice.

    Routine: share_lunch, share_weekend.

    Deal Sensitivity: subsidy_rate (Discount % of GMV), voucher_dependence.

    Speed/Convenience: turbo_intensity (Paid for speed?), tech_score (iOS vs Android).

    Scale: log_TOTAL_GMV, log_TOTAL_ORDERS (Kept for size context).

5. Next Steps (The Roadmap)

Immediate Action (Start Here):

    Execution: Run python main.py with the new feature set (updated in the last interaction).

    Validation: Check the Leaderboard. We are looking for K=4, 5, or 6 with a Silhouette Score > 0.35. This indicates distinct behavioral groups, not just size groups.

    Interpretation: Run the Snake Plot (Profiling) code to name the clusters (e.g., "The Daily Luncher," "The Weekend Parent").

Strategic Wishlist (Database Request): To perfect the model, we need to request these columns from the Data Team:

    PAYMENT_TYPE: To calculate share_credit_card (Friction/Income proxy).

    BASKET_TYPE: Split Grocery into FRESH vs PANTRY (Cooking Habit vs Stocking Habit).

    SEARCH_INTENT: AVG_SESSION_TIME (Browser vs Spearfisher).

Guardian Sign-off: The system is primed. The safety guards are active. The logic is sound. We are ready to revolutionize the investment strategy.