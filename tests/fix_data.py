#!/usr/bin/env python3
"""
Comprehensive Data Cleaning and Fixing Script
Permanently fixes the original customer_support_tickets.csv file
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DataCleaner:
    """Comprehensive data cleaning and fixing."""
    
    def __init__(self, input_file='data/customer_support_tickets.csv'):
        self.input_file = input_file
        self.backup_file = None
        self.df = None
        self.original_size = 0
        self.issues_found = {}
        
    def load_data(self):
        """Load and backup original data."""
        logger.info("="*70)
        logger.info("COMPREHENSIVE DATA CLEANING AND FIXING")
        logger.info("="*70)
        
        # Create backup
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.backup_file = f"{self.input_file}.backup_{timestamp}"
        
        logger.info(f"\n[1/10] Loading data from: {self.input_file}")
        
        if not Path(self.input_file).exists():
            logger.error(f"❌ File not found: {self.input_file}")
            return False
        
        # Create backup
        import shutil
        shutil.copy(self.input_file, self.backup_file)
        logger.info(f"✅ Backup created: {self.backup_file}")
        
        # Load data
        self.df = pd.read_csv(self.input_file)
        self.original_size = len(self.df)
        
        logger.info(f"✅ Loaded {self.original_size} records")
        logger.info(f"   Columns: {len(self.df.columns)}")
        logger.info(f"   Column names: {self.df.columns.tolist()}")
        
        return True
    
    def analyze_data_quality(self):
        """Comprehensive data quality analysis."""
        logger.info("\n[2/10] Analyzing data quality...")
        
        issues = {}
        
        # Check for missing values
        logger.info("\n  Missing Values:")
        missing = self.df.isnull().sum()
        for col in missing[missing > 0].index:
            count = missing[col]
            pct = count / len(self.df) * 100
            logger.info(f"    {col}: {count} ({pct:.1f}%)")
            issues[f'missing_{col}'] = count
        
        # Check for duplicates
        logger.info("\n  Duplicate Check:")
        duplicate_rows = self.df.duplicated().sum()
        logger.info(f"    Complete duplicates: {duplicate_rows}")
        issues['duplicate_rows'] = duplicate_rows
        
        # Check ticket subject + description duplicates
        if 'Ticket Subject' in self.df.columns and 'Ticket Description' in self.df.columns:
            content_dupes = self.df.duplicated(subset=['Ticket Subject', 'Ticket Description']).sum()
            logger.info(f"    Content duplicates: {content_dupes}")
            issues['content_duplicates'] = content_dupes
        
        # Check for placeholder issues
        logger.info("\n  Placeholder Check:")
        placeholder_patterns = [
            r'\{product_purchased\}',
            r'\{customer_name\}',
            r'\{order_id\}',
            r'\{date\}',
            r'\{amount\}',
            r'\{[^}]+\}'  # Any placeholder
        ]
        
        for pattern in placeholder_patterns:
            if 'Ticket Description' in self.df.columns:
                count = self.df['Ticket Description'].fillna('').str.contains(pattern, regex=True).sum()
                if count > 0:
                    placeholder_name = pattern.strip(r'\{\}')
                    logger.info(f"    {pattern}: {count} records")
                    issues[f'placeholder_{placeholder_name}'] = count
        
        # Check ticket types
        logger.info("\n  Ticket Type Check:")
        if 'Ticket Type' in self.df.columns:
            ticket_types = self.df['Ticket Type'].value_counts()
            logger.info(f"    Unique types: {len(ticket_types)}")
            for ticket_type, count in ticket_types.items():
                logger.info(f"      {ticket_type}: {count}")
        
        # Check data types and formats
        logger.info("\n  Data Type Check:")
        logger.info(f"    Column types:")
        for col, dtype in self.df.dtypes.items():
            logger.info(f"      {col}: {dtype}")
        
        # Check text lengths
        logger.info("\n  Text Length Analysis:")
        for text_col in ['Ticket Subject', 'Ticket Description']:
            if text_col in self.df.columns:
                lengths = self.df[text_col].fillna('').str.len()
                logger.info(f"    {text_col}:")
                logger.info(f"      Mean: {lengths.mean():.1f} chars")
                logger.info(f"      Min: {lengths.min()} chars")
                logger.info(f"      Max: {lengths.max()} chars")
                
                # Very short texts
                very_short = (lengths < 10).sum()
                if very_short > 0:
                    logger.info(f"      ⚠️  Very short (<10 chars): {very_short}")
                    issues[f'short_{text_col}'] = very_short
        
        self.issues_found = issues
        
        logger.info(f"\n✅ Found {len(issues)} types of data quality issues")
        
        return issues
    
    def fix_placeholders(self):
        """Replace all template placeholders with actual values."""
        logger.info("\n[3/10] Fixing template placeholders...")
        
        if 'Ticket Description' not in self.df.columns:
            logger.warning("  ⚠️  No 'Ticket Description' column found")
            return
        
        # Create combined text first
        self.df['_text_temp'] = (
            self.df['Ticket Subject'].fillna('') + ' ' + 
            self.df['Ticket Description'].fillna('')
        )
        
        replacements = 0
        
        # Replace {product_purchased} with actual product
        if 'Product Purchased' in self.df.columns:
            logger.info("  Replacing {product_purchased}...")
            before = self.df['_text_temp'].str.contains(r'\{product_purchased\}', regex=True).sum()
            
            for idx, row in self.df.iterrows():
                if '{product_purchased}' in str(row['_text_temp']):
                    product = str(row.get('Product Purchased', 'product'))
                    self.df.at[idx, '_text_temp'] = self.df.at[idx, '_text_temp'].replace(
                        '{product_purchased}', product
                    )
                    replacements += 1
            
            after = self.df['_text_temp'].str.contains(r'\{product_purchased\}', regex=True).sum()
            logger.info(f"    Replaced: {before - after} instances")
        
        # Replace {customer_name} with 'customer' (privacy)
        before = self.df['_text_temp'].str.contains(r'\{customer_name\}', regex=True).sum()
        if before > 0:
            logger.info("  Replacing {customer_name}...")
            self.df['_text_temp'] = self.df['_text_temp'].str.replace(
                r'\{customer_name\}', 'customer', regex=True
            )
            logger.info(f"    Replaced: {before} instances")
            replacements += before
        
        # Replace {order_id} with 'order' (privacy)
        before = self.df['_text_temp'].str.contains(r'\{order_id\}', regex=True).sum()
        if before > 0:
            logger.info("  Replacing {order_id}...")
            self.df['_text_temp'] = self.df['_text_temp'].str.replace(
                r'\{order_id\}', 'order', regex=True
            )
            logger.info(f"    Replaced: {before} instances")
            replacements += before
        
        # Replace any remaining placeholders with generic text
        remaining = self.df['_text_temp'].str.contains(r'\{[^}]+\}', regex=True).sum()
        if remaining > 0:
            logger.info(f"  Replacing {remaining} other placeholders...")
            self.df['_text_temp'] = self.df['_text_temp'].str.replace(
                r'\{[^}]+\}', 'item', regex=True
            )
            replacements += remaining
        
        logger.info(f"✅ Total replacements: {replacements}")
        
        # Verify no placeholders remain
        final_check = self.df['_text_temp'].str.contains(r'\{[^}]+\}', regex=True).sum()
        if final_check > 0:
            logger.warning(f"  ⚠️  {final_check} placeholders still remain!")
        else:
            logger.info("  ✅ All placeholders replaced")
    
    def clean_text(self):
        """Clean and normalize text fields."""
        logger.info("\n[4/10] Cleaning text fields...")
        
        if '_text_temp' not in self.df.columns:
            self.df['_text_temp'] = (
                self.df['Ticket Subject'].fillna('') + ' ' + 
                self.df['Ticket Description'].fillna('')
            )
        
        # Remove extra whitespace
        logger.info("  Normalizing whitespace...")
        self.df['_text_temp'] = self.df['_text_temp'].str.strip()
        self.df['_text_temp'] = self.df['_text_temp'].str.replace(r'\s+', ' ', regex=True)
        
        # Remove control characters
        logger.info("  Removing control characters...")
        self.df['_text_temp'] = self.df['_text_temp'].str.replace(r'[\x00-\x1F\x7F-\x9F]', '', regex=True)
        
        # Fix common encoding issues
        logger.info("  Fixing encoding issues...")
        replacements = {
            'â€™': "'",
            'â€œ': '"',
            'â€': '"',
            'â€"': '-',
            'Ã©': 'e',
            'Ã¨': 'e',
            'Ã ': 'a',
        }
        for old, new in replacements.items():
            self.df['_text_temp'] = self.df['_text_temp'].str.replace(old, new)
        
        logger.info("✅ Text cleaned")
    
    def remove_duplicates(self):
        """Remove duplicate records."""
        logger.info("\n[5/10] Removing duplicates...")
        
        before = len(self.df)
        
        # Remove exact duplicates
        self.df = self.df.drop_duplicates()
        after_exact = len(self.df)
        logger.info(f"  Removed {before - after_exact} exact duplicate rows")
        
        # Remove content duplicates (same subject + description)
        if '_text_temp' in self.df.columns:
            self.df = self.df.drop_duplicates(subset=['_text_temp', 'Ticket Type'])
            after_content = len(self.df)
            logger.info(f"  Removed {after_exact - after_content} content duplicates")
        
        total_removed = before - len(self.df)
        logger.info(f"✅ Total duplicates removed: {total_removed}")
    
    def handle_missing_values(self):
        """Handle missing values."""
        logger.info("\n[6/10] Handling missing values...")
        
        before = len(self.df)
        
        # Remove rows with missing essential fields
        essential_fields = ['Ticket Type']
        if '_text_temp' in self.df.columns:
            # Remove if text is missing or too short
            self.df = self.df[self.df['_text_temp'].str.len() >= 10]
            removed_short = before - len(self.df)
            logger.info(f"  Removed {removed_short} rows with very short text (<10 chars)")
            before = len(self.df)
        
        for field in essential_fields:
            if field in self.df.columns:
                self.df = self.df.dropna(subset=[field])
        
        removed_missing = before - len(self.df)
        logger.info(f"  Removed {removed_missing} rows with missing essential fields")
        
        logger.info(f"✅ Handled missing values")
    
    def standardize_labels(self):
        """Standardize ticket type labels."""
        logger.info("\n[7/10] Standardizing labels...")
        
        if 'Ticket Type' not in self.df.columns:
            logger.warning("  ⚠️  No 'Ticket Type' column found")
            return
        
        # Define standard categories
        standard_categories = {
            'Billing inquiry': ['billing', 'payment', 'invoice', 'charge'],
            'Cancellation request': ['cancel', 'cancellation', 'terminate'],
            'Product inquiry': ['product', 'question', 'inquiry', 'information'],
            'Refund request': ['refund', 'return', 'money back'],
            'Technical issue': ['technical', 'bug', 'error', 'problem', 'issue']
        }
        
        # Show current distribution
        logger.info("  Current ticket types:")
        current_types = self.df['Ticket Type'].value_counts()
        for ticket_type, count in current_types.items():
            logger.info(f"    {ticket_type}: {count}")
        
        # Map to standard categories
        def standardize_category(ticket_type):
            ticket_type_lower = str(ticket_type).lower()
            for standard, keywords in standard_categories.items():
                if any(keyword in ticket_type_lower for keyword in keywords):
                    return standard
            return ticket_type  # Keep original if no match
        
        self.df['Ticket Type'] = self.df['Ticket Type'].apply(standardize_category)
        
        # Show new distribution
        logger.info("\n  Standardized ticket types:")
        new_types = self.df['Ticket Type'].value_counts()
        for ticket_type, count in new_types.items():
            logger.info(f"    {ticket_type}: {count}")
        
        # Filter to only standard categories
        valid_categories = list(standard_categories.keys())
        before = len(self.df)
        self.df = self.df[self.df['Ticket Type'].isin(valid_categories)]
        removed = before - len(self.df)
        
        if removed > 0:
            logger.info(f"  Removed {removed} rows with non-standard categories")
        
        logger.info("✅ Labels standardized")
    
    def balance_classes(self):
        """Balance class distribution if needed."""
        logger.info("\n[8/10] Checking class balance...")
        
        if 'Ticket Type' not in self.df.columns:
            return
        
        # Get class counts
        class_counts = self.df['Ticket Type'].value_counts()
        logger.info("  Class distribution:")
        for cat, count in class_counts.items():
            pct = count / len(self.df) * 100
            logger.info(f"    {cat}: {count} ({pct:.1f}%)")
        
        # Check if severely imbalanced
        min_count = class_counts.min()
        max_count = class_counts.max()
        imbalance_ratio = max_count / min_count
        
        logger.info(f"\n  Imbalance ratio: {imbalance_ratio:.2f}:1")
        
        if imbalance_ratio > 3:
            logger.info("  ⚠️  Severe class imbalance detected")
            logger.info("  Consider balancing by:")
            logger.info("    - Collecting more data for minority classes")
            logger.info("    - Using class weights in training")
            logger.info("    - Applying SMOTE or oversampling")
        else:
            logger.info("  ✅ Class distribution is reasonable")
    
    def validate_cleaned_data(self):
        """Validate the cleaned data."""
        logger.info("\n[9/10] Validating cleaned data...")
        
        validation_passed = True
        
        # Check 1: No placeholders remain
        if '_text_temp' in self.df.columns:
            placeholders = self.df['_text_temp'].str.contains(r'\{[^}]+\}', regex=True).sum()
            if placeholders > 0:
                logger.error(f"  ❌ {placeholders} placeholders still remain!")
                validation_passed = False
            else:
                logger.info("  ✅ No placeholders found")
        
        # Check 2: All required columns present
        required_cols = ['Ticket Type']
        for col in required_cols:
            if col not in self.df.columns:
                logger.error(f"  ❌ Missing required column: {col}")
                validation_passed = False
            else:
                logger.info(f"  ✅ {col} present")
        
        # Check 3: No missing values in essential fields
        if 'Ticket Type' in self.df.columns:
            missing = self.df['Ticket Type'].isnull().sum()
            if missing > 0:
                logger.error(f"  ❌ {missing} missing Ticket Types")
                validation_passed = False
            else:
                logger.info("  ✅ No missing Ticket Types")
        
        # Check 4: Text length reasonable
        if '_text_temp' in self.df.columns:
            lengths = self.df['_text_temp'].str.len()
            too_short = (lengths < 10).sum()
            if too_short > 0:
                logger.warning(f"  ⚠️  {too_short} texts are very short")
            else:
                logger.info("  ✅ All texts have reasonable length")
        
        # Check 5: Data size reasonable
        if len(self.df) < 1000:
            logger.warning(f"  ⚠️  Only {len(self.df)} records remaining (may be too few)")
        else:
            logger.info(f"  ✅ {len(self.df)} records (good size)")
        
        if validation_passed:
            logger.info("\n✅ All validation checks passed!")
        else:
            logger.error("\n❌ Some validation checks failed!")
        
        return validation_passed
    
    def save_fixed_data(self):
        """Save the permanently fixed data."""
        logger.info("\n[10/10] Saving fixed data...")
        
        # Create output DataFrame with only essential columns
        output_df = pd.DataFrame()
        
        # Add fixed text
        if '_text_temp' in self.df.columns:
            output_df['Ticket Subject'] = self.df['_text_temp'].str[:100]  # First 100 chars as subject
            output_df['Ticket Description'] = self.df['_text_temp']
        else:
            output_df['Ticket Subject'] = self.df.get('Ticket Subject', '')
            output_df['Ticket Description'] = self.df.get('Ticket Description', '')
        
        # Add other columns
        output_df['Ticket Type'] = self.df['Ticket Type']
        
        # Add metadata columns if they exist
        metadata_cols = [
            'Product Purchased', 'Ticket Status', 'Ticket Priority',
            'Ticket Channel', 'Customer Satisfaction Rating'
        ]
        for col in metadata_cols:
            if col in self.df.columns:
                output_df[col] = self.df[col]
        
        # Save fixed data
        output_file = self.input_file.replace('.csv', '_FIXED.csv')
        output_df.to_csv(output_file, index=False)
        logger.info(f"✅ Fixed data saved to: {output_file}")
        
        # Also overwrite original if requested
        logger.info("\n  Overwrite original file? (y/n)")
        logger.info(f"  Original: {self.input_file}")
        logger.info(f"  Backup: {self.backup_file}")
        
        # For automated script, always create new file, don't overwrite
        logger.info(f"\n  Original file preserved")
        logger.info(f"  Use '{output_file}' for training")
        
        return output_file
    
    def print_summary(self):
        """Print comprehensive summary."""
        logger.info("\n" + "="*70)
        logger.info("DATA CLEANING SUMMARY")
        logger.info("="*70)
        
        logger.info(f"\nOriginal data: {self.original_size} records")
        logger.info(f"Final data: {len(self.df)} records")
        logger.info(f"Records removed: {self.original_size - len(self.df)}")
        logger.info(f"Retention rate: {len(self.df)/self.original_size*100:.1f}%")
        
        logger.info(f"\nIssues found and fixed:")
        for issue, count in self.issues_found.items():
            logger.info(f"  - {issue}: {count}")
        
        logger.info(f"\nFinal data quality:")
        if 'Ticket Type' in self.df.columns:
            logger.info(f"  Ticket types: {self.df['Ticket Type'].nunique()}")
            for cat, count in self.df['Ticket Type'].value_counts().items():
                pct = count / len(self.df) * 100
                logger.info(f"    {cat}: {count} ({pct:.1f}%)")
        
        if '_text_temp' in self.df.columns:
            lengths = self.df['_text_temp'].str.len()
            logger.info(f"\n  Text statistics:")
            logger.info(f"    Mean length: {lengths.mean():.1f} chars")
            logger.info(f"    Min length: {lengths.min()} chars")
            logger.info(f"    Max length: {lengths.max()} chars")
        
        logger.info("\n" + "="*70)
        logger.info("✅ DATA CLEANING COMPLETE!")
        logger.info("="*70)
    
    def run(self):
        """Run complete data cleaning pipeline."""
        if not self.load_data():
            return False
        
        self.analyze_data_quality()
        self.fix_placeholders()
        self.clean_text()
        self.remove_duplicates()
        self.handle_missing_values()
        self.standardize_labels()
        self.balance_classes()
        
        if not self.validate_cleaned_data():
            logger.error("\n❌ Validation failed! Check issues above.")
            return False
        
        fixed_file = self.save_fixed_data()
        self.print_summary()
        
        logger.info(f"\n🎉 SUCCESS!")
        logger.info(f"\nNext steps:")
        logger.info(f"1. Review fixed file: {fixed_file}")
        logger.info(f"2. Use for training:")
        logger.info(f"   python ticket_classifier/scripts/train.py \\")
        logger.info(f"       --data_file {fixed_file} \\")
        logger.info(f"       --model_dir models/distilbert_classifier")
        
        return True


def main():
    """Main execution."""
    import sys
    
    # Get input file from command line or use default
    input_file = sys.argv[1] if len(sys.argv) > 1 else 'data/customer_support_tickets.csv'
    
    cleaner = DataCleaner(input_file)
    success = cleaner.run()
    
    if success:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()