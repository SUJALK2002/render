"""
Synthetic Lead and User Profile Generator.
"""

from typing import Any, Dict, List


class SyntheticDataGenerator:
    """Generates synthetic lead data and user scenarios for evaluation and seeding."""

    def generate_users(self, count: int = 50) -> List[Dict[str, Any]]:
        """Placeholder for generating mock user profiles."""
        raise NotImplementedError("SyntheticDataGenerator.generate_users will be implemented in later phases.")

    def generate_loan_catalog(self) -> List[Dict[str, Any]]:
        """Placeholder for generating synthetic loan products catalog."""
        raise NotImplementedError("SyntheticDataGenerator.generate_loan_catalog will be implemented in later phases.")
