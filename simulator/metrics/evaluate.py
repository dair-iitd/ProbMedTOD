"""
Production-ready medical diagnosis evaluation script.

This script evaluates diagnostic accuracy by comparing predicted diagnoses
against ground truth ICD codes from medical dialogue datasets.
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from collections import Counter


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    missing_mappings: int
    correct_at_1_list: List[int] = None
    correct_at_3_list: List[int] = None
    correct_at_5_list: List[int] = None
    mrr_list: List[float] = None
    number_of_turns: List[int] = None
    dialog_status: List[str] = None

    @property
    def top1_accuracy(self) -> float:
        return sum(self.correct_at_1_list) / len(self.correct_at_1_list) if len(self.correct_at_1_list) > 0 else 0.0
    
    @property
    def top3_accuracy(self) -> float:
        return sum(self.correct_at_3_list) / len(self.correct_at_3_list) if len(self.correct_at_3_list) > 0 else 0.0
    
    @property
    def top5_accuracy(self) -> float:
        return sum(self.correct_at_5_list) / len(self.correct_at_5_list) if len(self.correct_at_5_list) > 0 else 0.0

    @property
    def mrr(self) -> float:
        return sum(self.mrr_list) / len(self.mrr_list) if len(self.mrr_list) > 0 else 0.0

    @property
    def dialogue_status(self) -> Dict:
        return {k: v for k, v in Counter(self.dialog_status).most_common()}

    def to_dict(self) -> Dict:
        """Convert metrics to dictionary format."""
        return {
            'total_dialogs': len(self.correct_at_1_list),
            'missing_mappings': self.missing_mappings,
            'mrr': round(self.mrr, 4),
            'top1_accuracy': round(self.top1_accuracy, 4),
            'top3_accuracy': round(self.top3_accuracy, 4),
            'top5_accuracy': round(self.top5_accuracy, 4),
            'number_of_turns': sum(self.number_of_turns) / len(self.number_of_turns),
            'dialogue_status': {k: v for k, v in Counter(self.dialog_status).most_common()},
        }

    def get_labels(self) -> Dict:
        """Get labels for metrics."""
        return {
            "mrr": self.mrr_list,
            "hit@1": self.correct_at_1_list,
            "hit@3": self.correct_at_3_list,
            "hit@5": self.correct_at_5_list,   
        }


class DiagnosisEvaluator:
    """Evaluates diagnosis prediction accuracy."""
    
    def __init__(self, structure_file: Path, logger: Optional[logging.Logger] = None):
        """
        Initialize evaluator with disease-to-ICD mapping.
        
        Args:
            structure_file: Path to JSON file mapping diseases to ICD codes
            logger: Optional logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
        self.dis2icd = self._load_structure(structure_file)
        
    def _load_structure(self, structure_file: Path) -> Dict[str, str]:
        """Load disease to ICD code mapping."""
        try:
            with open(structure_file, 'r', encoding='utf-8') as f:
                structure = json.load(f)
            
            if 'name' in structure[0]:
                dis2icd = {
                    # item['disease'].lower(): item['icd_code'] 
                    item['name'].lower(): item['icd_code']
                    for item in structure
                }
            elif 'disease' in structure[0]:
                dis2icd = {
                    item['disease'].lower(): item['icd_code'] 
                    for item in structure
                }
            else:
                raise KeyError("Structure file must contain 'name' or 'disease' key for disease names.")
            self.logger.info(f"Loaded {len(dis2icd)} disease-ICD mappings")
            return dis2icd
            
        except FileNotFoundError:
            self.logger.error(f"Structure file not found: {structure_file}")
            raise
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON in structure file: {e}")
            raise
        except KeyError as e:
            self.logger.error(f"Missing required key in structure file: {e}")
            raise
    
    def extract_predictions(self, dialog: List[Dict]) -> List[str]:
        """
        Extract predicted ICD codes from dialog.
        
        Args:
            dialog: List of dialog turns
            
        Returns:
            List of predicted ICD codes in ranked order
        """
        preds = []
        missing_diseases = []
        
        try:
            # Extract DDX from last turn
            # ddx_obj = dialog[-1].get('ddx', {}).get('ddx', [])
            ddx_obj = dialog[-1]['ddx']['ddx']
            ddx = [x['diagnosis'].lower() for x in ddx_obj]
            
            for disease in ddx:
                if disease in self.dis2icd:
                    preds.append(self.dis2icd[disease])
                else:
                    preds.append("NONE")
                    missing_diseases.append(disease)

        except (KeyError, IndexError, TypeError) as e:
            self.logger.error(f"Error extracting predictions from dialog: {e}")
            raise
        
        return preds, len(missing_diseases)

    def extract_ddx_status(self, dialog: List[Dict]) -> str:
        """
        Extract DDX status from dialog.
        
        Args:
            dialog: List of dialog turns
            
        Returns:
            DDX status string
        """
        for entry in dialog:
            if entry.get('speaker') == 'system':
                return entry.get("utterance", "Missing")

        return "Dialogue Incomplete"

    def evaluate(
        self, 
        dialogs: Dict[int, List[Dict]], 
        ground_truth_icds: List[str],
        coarse: bool = False,
        ids_to_use: Optional[List[int]] = None
    ) -> EvaluationMetrics:
        """
        Evaluate prediction accuracy across all dialogs.
        
        Args:
            dialogs: Dictionary mapping dialog IDs to dialog content
            ground_truth_icds: List of ground truth ICD codes
            
        Returns:
            EvaluationMetrics object with results
        """
        correct_at_1_list = []
        correct_at_3_list = []
        correct_at_5_list = []
        mrr_list = []
        dids_to_rerun = []
        total_missing = 0
        number_of_turns = []
        status_list = []

        dids = sorted(dialogs.keys())
        for did in dids:
            if did >= len(ground_truth_icds):
            # if did >= 1100:
                continue
            if ids_to_use and did not in ids_to_use:
                continue
            dialog = dialogs[did]
            number_of_turns.append((len(dialog) - 1) // 2)
            primary_icd = ground_truth_icds[did]
            if primary_icd == "IGNORE":
                continue

            status_list.append(self.extract_ddx_status(dialog))

            try:
                preds, missing = self.extract_predictions(dialog)
                preds = [p.replace('.', '') for p in preds]
            except:
                dids_to_rerun.append(did)
                preds, missing = [], 0
            if coarse:
                preds = [p[:3] for p in preds]
            total_missing += missing

            if primary_icd in preds:
                rank = preds.index(primary_icd) + 1
                mrr_list.append(1.0 / rank)
                correct_at_1_list.append(1 if rank == 1 else 0)
                correct_at_3_list.append(1 if rank <= 3 else 0)
                correct_at_5_list.append(1 if rank <= 5 else 0)
            else:
                mrr_list.append(0.0)
                correct_at_1_list.append(0)
                correct_at_3_list.append(0)
                correct_at_5_list.append(0)
        
        if dids_to_rerun:
            self.logger.info(f"Dialogs to rerun due to errors: {dids_to_rerun} {len(dids_to_rerun)} total")
        return EvaluationMetrics(
            missing_mappings=total_missing,
            correct_at_1_list=correct_at_1_list,
            correct_at_3_list=correct_at_3_list,
            correct_at_5_list=correct_at_5_list,
            mrr_list=mrr_list,
            number_of_turns=number_of_turns,
            dialog_status=status_list
        )


def load_dialogs(results_dir: Path, logger: logging.Logger) -> Dict[int, List[Dict]]:
    """
    Load all dialog JSON files from results directory.
    
    Args:
        results_dir: Directory containing dialog JSON files
        logger: Logger instance
        
    Returns:
        Dictionary mapping dialog IDs to dialog content
    """
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")
    
    files = [f for f in results_dir.iterdir() if f.suffix == '.json']
    
    # Sort by numeric filename
    files = sorted(files, key=lambda x: int(x.stem))
    
    dialogs = {}
    for file in files:
        try:
            dialog_id = int(file.stem)
            with open(file, 'r', encoding='utf-8') as f:
                dialogs[dialog_id] = json.load(f)
        except (ValueError, json.JSONDecodeError) as e:
            logger.error(f"Error loading {file}: {e}")
            continue
    
    logger.info(f"Loaded {len(dialogs)} dialogs from {results_dir}")
    return dialogs


def load_ground_truth(input_file: Path, logger: logging.Logger) -> List[str]:
    """
    Load ground truth ICD codes from input file.
    
    Args:
        input_file: Path to JSONL file with ground truth
        logger: Logger instance
        
    Returns:
        List of ICD codes
    """
    try:
        df = pd.read_json(input_file, lines=True)
        if 'seed_diagnosis_id' in df.columns:
            icds = df['seed_diagnosis_id'].tolist()
            icds = [x.replace('.', '') for x in icds]
        elif 'primary_diagnosis_icd' in df.columns:
            icds = df['primary_diagnosis_icd'].tolist()
            icds = [x[0].replace('.', '') for x in icds]
        elif 'primary_diagnosis_icd10' in df.columns:
            icds = df['primary_diagnosis_icd10'].tolist()
            icds = [x[0].replace('.', '') for x in icds]
        else:
            raise ValueError("Input data must contain 'seed_diagnosis_id' or 'primary_diagnosis_id' column.")

        icnt = 0
        for i in range(len(icds)):
            if df.iloc[i]['cc_response'] == 'ignore':
                icds[i] = "IGNORE"
                icnt += 1
        logger.info(f"Loaded {len(icds)} ground truth ICD codes from {input_file}, with {icnt} marked as IGNORE")
        return icds
    except FileNotFoundError:
        logger.error(f"Input file not found: {input_file}")
        raise
    except KeyError:
        logger.error("'seed_diagnosis_id' column not found in input file")
        raise


def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('evaluation.log', mode='w')
        ]
    )
    return logging.getLogger(__name__)


def save_results(metrics: EvaluationMetrics, output_file: Optional[Path]):
    """Save evaluation results to JSON file."""
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(metrics.get_labels(), f, indent=2)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate medical diagnosis predictions',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--results-dir',
        type=Path,
        required=True,
        help='Directory containing dialog result JSON files'
    )
    parser.add_argument(
        '--input-file',
        type=Path,
        required=True,
        help='JSONL file with ground truth ICD codes'
    )
    parser.add_argument(
        '--structure-file',
        type=Path,
        required=True,
        help='JSON file mapping diseases to ICD codes'
    )
    parser.add_argument(
        '--output-file',
        type=Path,
        help='Output file for evaluation metrics (JSON)'
    )
    parser.add_argument(
        '--csv-file',
        type=Path,
        help='Output csv file for evaluation metrics (JSON)'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        help='Name of the model being evaluated (for CSV output)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    parser.add_argument(
        '--coarse',
        action='store_true',
        help='Use coarse-grained evaluation'
    )
    parser.add_argument(
        "--ids-to-use",
        type=str,
        default=None,
        help="JSON file containing a list of patient case IDs to run (0-indexed). If not provided, all cases will be run.",
    )

    return parser.parse_args()


def main():
    """Main evaluation pipeline."""
    args = parse_args()
    logger = setup_logging(args.verbose)

    ids_to_use = None
    if args.ids_to_use:
        with open(args.ids_to_use, 'r') as f:
            ids_to_use = json.load(f)
            ids_to_use = [int(i) for i in ids_to_use] 

    try:
        # Load data
        logger.info("Starting evaluation pipeline")
        dialogs = load_dialogs(args.results_dir, logger)
        ground_truth = load_ground_truth(args.input_file, logger)
        if args.coarse:
            ground_truth = [code[:3] for code in ground_truth]
        # print(f'GROUND TRUTH {len(ground_truth)}')
        # print(ground_truth[:5])

        # Initialize evaluator and run evaluation
        evaluator = DiagnosisEvaluator(args.structure_file, logger)
        metrics = evaluator.evaluate(dialogs, ground_truth, coarse=args.coarse, ids_to_use=ids_to_use)
        
        # Display results
        logger.info("=" * 50)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 50)
        for key, value in metrics.to_dict().items():
            logger.info(f"{key}: {value}")
        
        logger.info(f"Unique diseases in gold standard: {len(set(ground_truth))}")

        # Save results
        if args.output_file:
            save_results(metrics, args.output_file)
            logger.info(f"Results saved to {args.output_file}")

        if args.csv_file:
            assert not args.coarse, "CSV output is only supported for fine-grained evaluation"
            # APPEND TO CSV, Create if it doesn't exist
            if not args.csv_file.exists():
                df = pd.DataFrame(columns=['model_name', 'mrr', 'top1_accuracy', 'top3_accuracy', 'top5_accuracy', 'statuses'])
                df.to_csv(args.csv_file, index=False)
            df = pd.read_csv(args.csv_file)
            df.loc[len(df)] = [args.model_name, metrics.mrr, metrics.top1_accuracy, metrics.top3_accuracy, metrics.top5_accuracy, metrics.dialogue_status]
            df.to_csv(args.csv_file, index=False)
            logger.info(f"Results saved to {args.csv_file}")

        logger.info("Evaluation completed successfully")
        return 0
        
    except Exception as e:
        logger.exception(f"Evaluation failed: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
