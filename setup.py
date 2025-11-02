"""Setup configuration for ticket_classifier package."""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="ticket_classifier",
    version="2.0.0",
    author="ML Engineer",
    description="Production-grade support ticket classification system using DistilBERT",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=["tests*", "docs*"]),
    python_requires=">=3.8",
    install_requires=requirements,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    entry_points={
        "console_scripts": [
            "ticket-train=ticket_classifier.scripts.train:main",
            "ticket-evaluate=ticket_classifier.scripts.evaluate:main",
            "ticket-predict=ticket_classifier.scripts.predict:main",
        ],
    },
)
