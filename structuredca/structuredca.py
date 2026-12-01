
# Imports ----------------------------------------------------------------------
import os.path
from os import cpu_count
from typing import Union, Literal, List, Dict
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
from littlecsv import CSV
from structuredca.utils import Logger, format_str
from structuredca.sequence import Sequence, FastaReader, FastaStream, PairwiseAlignment, AminoAcid
from structuredca.structure import Structure, StructureReader
from structuredca.aligner import StructureSequenceAlignment
from structuredca.dca_model import DCAModel
from structuredca.dca_model.dca_solvers import DCASolver
from structuredca.dca_model.data_structures import SparseJ


# Main -------------------------------------------------------------------------
class StructureDCA:
    """StructureDCA: Structure-informed DCA model of an MSA."""


    # Constants ----------------------------------------------------------------
    ACCEPTED_MSA_EXTENSIONS = FastaStream.ACCEPTED_MSA_EXTENSIONS
    ACCEPTED_STRUCTURE_EXTENTIONS = StructureReader.ACCEPTED_EXTENTIONS


    # Constructors -------------------------------------------------------------
    def __init__(
            self,
            msa_path: Union[str, Path],
            pdb_path: Union[str, Path, None],
            chains: str="A",
            homomeric_chains: Union[None, str]=None,
            distance_cutoff: Union[None, float]=8.00,
            lambda_h: float=1.00,
            lambda_J: float=1.00,
            lambda_asymptotic: float=0.001,
            exclude_gaps: bool=True,
            min_seqid: Union[None, float]=0.25,
            weights_seqid: Union[None, float]=0.80,
            use_contacts_plddt_filter: bool=False,
            contacts_plddt_cutoff: float=70.0,
            contacts_plddt_keep_window: int=1,
            contacts_gap_cutoff: Union[None, float]=None,
            theta_regularization: float=0.10,
            count_target_sequence: bool=True,
            ignore_hydrogen_atoms: bool=True,
            ignore_backbone_atoms: bool=True,
            num_threads: int=4,
            solver: Union[Literal["plmDCA"], DCASolver]="plmDCA",
            max_iterations: int=2000,
            use_sparse_J: bool=True,
            init_dca=True,
            distance_cache_path: Union[None, str, Path]=None,
            rsa_cache_path: Union[None, str, Path]=None,
            weights_cache_path: Union[None, str, Path]=None,
            dca_cache_path: Union[None, str, Path]=None,
            verbose: bool=True,
            log_gd_steps: bool=False,
            disable_warnings: bool=False,
            disable_log_colors: bool=False,
            disable_solver_logs: bool=False,
        ):
        
        """Structure-informed DCA model of a multiple sequence alignment (MSA).

        Parameters
        ----------
        msa_path : str
            path to MSA file ('.fasta', '.a2m' or '.a3m', optionally gzipped)
        pdb_path : str or None
            path to 3D structure file ('.pdb', '.ent' or '.cif', optionally gzipped)
        chains : str, default="A"
            target chain(s) in the PDB corresponding to the target sequence of the MSA
        homomeric_chains : str or None, optional
            homomer groups to consider inter-chains contacts (e.g. 'ABC' for homo-trimer or 'AC:BD' for two homo-dimers)

        distance_cutoff : float or None, default=8.0
            distance threshold (in Å) to consider a residue-residue contact
        lambda_h : float, default=1.0
            L2 regularization for fields h
        lambda_J : float, default=1.0
            L2 regularization for couplings J
        lambda_asymptotic : float, default=0.001
            L2 regularization asymptotic correction (when Neff -> +inf)
        exclude_gaps : bool, default=True
            exclude gaps from the DCA model (if False, consider gap as the 21th amino acid)
        min_seqid : float or None, default=0.25
            sequences which sequence-identity with target sequence is below this will be discarded (set None to ignore)
        weights_seqid : float or None, default=0.80
            sequence-identity threshold for sequences weighting (set None to ignore)
        use_contacts_plddt_filter : bool, default=False
            remove contacts at positions where pLDDT is lower than a given threshold in predicted structures
        contacts_plddt_cutoff : float, default=70.0
            pLDDT threshold below which contacts are discarded
        contacts_plddt_keep_window : int, default=1
            if contacts_plddt_cutoff is used: size of the position window where contacts falling below the pLDDT threshold are still kept
        contacts_gap_cutoff : float or None, optional
            remove contacts at positions where gap-ratio is higher than this threshold
        theta_regularization : float, default=0.10
            regularization at frequency level (only for initialization of DCA coefficients h)
        count_target_sequence : bool, default=True
            count target (first) sequence of the MSA for the DCA model

        ignore_hydrogen_atoms : bool, default=True
            ignore hydrogen atoms to compute res-res distances and RSA
        ignore_backbone_atoms : bool, default=True
            ignore backbone atoms to compute res-res distances 

        num_threads : int, default=4
            number of CPU threads for solver
        solver : {"plmDCA"} or DCASolver, default="plmDCA"
            DCA solver to use
        max_iterations : int, default=2000
            maximum number of gradient descent iterations
        use_sparse_J : bool, default=True
            use sparse representation for coupling matrix J
        init_dca : bool, default=True
            initialize DCA model on construction

        distance_cache_path : str or None, optional
            path to cache residue distance matrix (.npy)
        rsa_cache_path : str or None, optional
            path to cache RSA values
        weights_cache_path : str or None, optional
            path to cache sequence weights
        dca_cache_path : str or None, optional
            path to cache DCA parameters (h, J)

        verbose : bool, default=True
            enable logging
        log_gd_steps : bool, default=False
            log gradient descent steps
        disable_warnings : bool, default=False
            disable warnings (use with caution)
        disable_log_colors : bool, default=False
            disable use of colors in logs
        disable_solver_logs : bool, default=False
            disable logs of the C++ DCA-solver (plmDCA by default)

        Examples
        --------
        >>> from structuredca import StructureDCA
        >>> sdca = StructureDCA("msa.fasta", "structure.pdb", "A")
        >>> sdca.eval_mutation("K24M")
        >>> sdca.eval_mutations_table()

        Attributes
        ----------
        msa_length : int
            length of the target sequence of the MSA
        msa_depth : int
            number of sequences in the MSA
        n_states : int
            number of states (21: 20 amino acids + 1 gap)
        h : ndarray of shape (L, q), np.float32
            DCA fields coefficients
        J : SparseJ or ndarray, np.float32
            DCA couplings coefficients (access with J[i, j] and J[i, j][a, b] but not J[i, j, a, b])
        alignment : PairwiseAlignment
            alignment between target chain(s) in PDB and target sequence in MSA
        distance_matrix : ndarray of shape (L, L), np.float32
            res-res distance matrix
        contacts : ndarray of shape (L, L), bool
            res-res contact matrix
        rsa_array : ndarray of shape (L,), np.float32
            array of RSA values for each residue / MSA position
        plddt_array : ndarray of shape (L,), np.float32
            array of pDLLT (or B-factor) values for each residue / MSA position
        gap_ratios_array : ndarray of shape (L,), np.float32
            array of gap ratios values for each MSA position
        """

        # Guardian, Logger and base properties
        msa_path = str(msa_path)
        self.name = FastaReader.filename(msa_path)
        self.logger = Logger(
            verbose,
            disable_warnings=disable_warnings,
            disable_solver_logs=disable_solver_logs,
            step_prefix="StructureDCA",
            warning_note=f" in {self}",
        )
        if disable_log_colors:
            self.logger.use_colors = False
        self.log_gd_steps = log_gd_steps
        self.dca_cache_path = str(dca_cache_path) if dca_cache_path is not None else None
        self.use_contacts_plddt_filter = use_contacts_plddt_filter
        self.contacts_plddt_cutoff = contacts_plddt_cutoff
        self.contacts_plddt_keep_window = contacts_plddt_keep_window
        self.distance_cutoff = distance_cutoff
        if self.logger.verbose:
            print("\n--------------------------------------------------------------------------------")
        self.logger.step(f"Initialize {self}.")

        # Early guard for coefficients
        weights_cache_path = str(weights_cache_path) if weights_cache_path is not None else None
        if weights_cache_path is not None: 
            assert weights_cache_path.endswith(".npz"), f"ERROR in StructureDCA: weights_cache_path='{weights_cache_path}' should end with '.npz'."

        # Init target sequence (first sequence in the MSA)
        self.logger.step("Read MSA target sequence (first sequence in the MSA).")
        self.target_sequence: Sequence = FastaReader.read_first_sequence(msa_path)
        self.logger.log(f" * sequence: '{self.target_sequence.seq_short(30)}' (l={self.L})")

        # Init structure
        pdb_path = str(pdb_path) if pdb_path is not None else None
        if pdb_path is None: # Case: create a decoy fully-connected structure from target_sequence
            pdb_path = self.target_sequence
        distance_cache_path = str(distance_cache_path) if distance_cache_path is not None else None
        rsa_cache_path = str(rsa_cache_path) if rsa_cache_path is not None else None
        self.structure = Structure(
            pdb_path,
            chains,
            homomeric_chains=homomeric_chains,
            ignore_hydrogen_atoms=ignore_hydrogen_atoms,
            ignore_backbone_atoms=ignore_backbone_atoms,
            solve_rsa=True,
            solve_distances=True,
            distance_cache_path=distance_cache_path,
            rsa_cache_path=rsa_cache_path,
            logger=self.logger,
        )

        # Too much CPU warning
        if self.L < num_threads:
            self.logger.warning(f"num_threads={num_threads} exeeds MSA target sequence length {self.L}: value was adapted: {num_threads} -> {self.L}.")
            num_threads = self.L
        num_cpu_total = cpu_count()
        if num_cpu_total is None or num_cpu_total < num_threads:
            self.logger.warning(f"num_threads={num_threads} exeeds total number of CPUs detected on current machine (num_cpu_total={num_cpu_total}).")
        
        # Init structure - sequence aligner
        self.structure_sequence_alignment = StructureSequenceAlignment(
            self.structure,
            self.target_sequence,
            logger=self.logger,
        )

        # Init contacts based on distance_cutoff and pLDDT
        n_contacts_max = self.L**2 - self.L # all pairs of residues counting twice (i, j) and (j, i) and except contacts with self (i, i)
        contacts: NDArray[np.bool_]
        if self.distance_cutoff is None:    # Set that all non-self couplings are contacts
            contacts = np.ones((self.L, self.L), np.bool_)
            for i in range(self.L):         # Disable contacts at diagonal
                contacts[i, i] = False
            n_contacts = n_contacts_max
        else:                               # Set contacts for which d(i, j) < d_thr as contacts
            if self.distance_cutoff < 0.0:
                raise ValueError(f"ERROR in {self}: distance_cutoff={distance_cutoff} schould be positive.")
            self.logger.step(f"Set distance-based contacts matrix [{self.L}x{self.L}] (for sparse DCA).")
            self.logger.log(f" * distance_cutoff: {distance_cutoff:.2f}")
            plddt_filter = self.get_plddt_filter()
            contacts = (self.distance_matrix < distance_cutoff) & plddt_filter
            for i in range(self.L):         # Disable contacts at diagonal
                contacts[i, i] = False
            n_contacts = int(np.sum(contacts))
            self.logger.log(f" * remaining couplings: {n_contacts} / {n_contacts_max} ({100.0*n_contacts / (n_contacts_max):.2f} %)")
        self.logger.log(f" * average contacts by position: {n_contacts / self.L:.2f}")

        # Initialize weights wh and wJ using RSA-complement
        wh = 1.0 - np.minimum(self.rsa_array, 100.0) / 100.0 # h_weights (L): (1 - RSAc[i])
        wJ = (wh[:, None] + wh[None, :]) / 2.0 # J_weights (L, L): ((1 - RSAc[i]) + (1 - RSAc[j])) / 2

        # Initialize DCA model (h and J coefficients)
        self.logger.step(f"Initialize DCA solver.")
        self.dca_model = DCAModel(
            msa_path=msa_path,
            name=self.name,
            contacts=contacts,
            wh=wh,
            wJ=wJ,
            lambda_h=lambda_h,
            lambda_J=lambda_J,
            lambda_asymptotic=lambda_asymptotic,
            exclude_gaps=exclude_gaps,
            min_seqid=min_seqid,
            weights_seqid=weights_seqid,
            contacts_gap_cutoff=contacts_gap_cutoff,
            theta_regularization=theta_regularization,
            count_target_sequence=count_target_sequence,
            num_threads=num_threads,
            solver=solver,
            max_iterations=max_iterations,
            use_sparse_J=use_sparse_J,
            weights_cache_path=weights_cache_path,
            logger=self.logger,
            log_gd_steps=self.log_gd_steps,
        )
        # Assign Energy evaluation methods DCAModel directly to StructureDCA
        self.n_contacts = self.dca_model.n_contacts
        self.avg_contacts = self.dca_model.avg_contacts
        self.eval_mutation = self.dca_model.eval_mutation
        self.position_probabilities = self.dca_model.position_probabilities
        self.eval_mutation_hJ = self.dca_model.eval_mutation_hJ
        self.eval_mutation_hJarr = self.dca_model.eval_mutation_hJarr
        self.eval_sequence = self.dca_model.eval_sequence
        self.eval_sequence_hJ = self.dca_model.eval_sequence_hJ


        # Init DCA unless specified otherwise
        if init_dca:
            self.init_dca()
        else:
            msg = (
                "DCA initialization was prevented by parameter init_dca=False \n"
                " -> please run sdca.init_dca() before using the DCA model"
            )
            self.logger.warning(msg)

    def init_dca(self) -> "StructureDCA":
        """StructureDCA.init_dca(): Initialize / Solve DCA model: h, J coefficients.
        - If dca_cache_path is not None and file already exists, read DCA coefficients from file
        - If dca_cache_path is not None and file does not exists, write DCA coefficients to file
        """

        # Case: DCA already initialized
        if self.dca_model.is_initialized:
            self.logger.warning("DCA model already initialized -> StructureDCA.init_dca() was skipped.")
            return self

        # Case: DCA coefficients are saved in cache
        if self.dca_cache_path is not None and os.path.isfile(self.dca_cache_path):
            self.dca_model.read_coeff(self.dca_cache_path, logger=self.logger)
            return self
        
        # Base Case: Solve DCA model
        self.dca_model.init_dca()
        if self.dca_cache_path is not None:
            self.dca_model.write_coeff(self.dca_cache_path)
        return self


    # Evaluate Mutations Scores (Evolutionary Energy) --------------------------
    def eval_mutations_table(
            self,
            mutations: Union[None, List[str]]=None,
            as_in_pdb: bool=False,
            background_sequence: Union[None, str]=None,
            save_path: Union[None, str, Path]=None,
            round_digit: Union[None, int]=6,
            sep: str=",",
            log_output_sample: bool=False,
            n_output_sample_lines: int=10,
        ) -> List[Dict[str, Union[str, float]]]:
        """
        Evaluate DCA score (Evolutionary Delta Energy, 'dE') for a list of mutations.
            -> dE > 0 means unfavorable / destabilizing mutation
            -> if 'mutations' is not specified, it will predict all single-site missense mutations
        
        Parameters:
            mutations (List[str]): List of mutations like: ['M13G', 'M13G:H15k'].
            as_in_pdb (bool, False): Set True to provide mutations with respect to ATOM lines in PDB file (like 'MA12G' instead of 'M13G').
            background_sequence (str=None): alternative target sequence to mutate from
            save_path (str, None): Path to a '.csv' file to save results.
            round_digit (int, 6): Parameter to round all numerical values.
            sep (str, ','): Separator of the '.csv' file.
            log_output_sample (bool, False): Log a sample of the generated output.
            n_output_sample_lines (int, 10): if log_output_sample, how many lines are logged
        
        Returns:
            List[Dict[str, Any]]: A list of dictionaries for each mutation containing properties
            - 'mutation_fasta': mutation as represented in the fasta format (first residue is 1 and then increment)
            - 'mutation_pdb': mutation as represented in the ATOM lines of the PDB
            - 'StructureDCA': dE, delta evolutionary energy DCA score (dE = dh + dJ) of mutation
            - 'RSA*StructureDCA': dE, delta evolutionary energy DCA score (dE = dh + dJ) of mutation, reweighted by RSA
            - 'RSA': RSA of mutated residue(s) (separated by ':')
            - 'pLDDT': pLDDT of mutated residue(s) (separated by ':')
            - 'gap_ratio': gap_ratio of mutated residue(s) (separated by ':')
            - 'warnings': warnings tags if there are some (separated by ':')
        """

        # Save path guardians
        save_path = str(save_path) if save_path is not None else None
        if save_path is not None:
            save_path = os.path.abspath(save_path)
            assert save_path.endswith(".csv"), f"ERROR in {self}: in sdca.eval_mutations_table(): save_path='{save_path}' should be a '.csv' file."

            # Create output directory if it does not exist
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Set background sequence to self.target_sequence if it is not specified
        if background_sequence is None:
            target_sequence = self.target_sequence
        else:
            target_sequence = Sequence("custom_background_sequence", background_sequence)

        # Sep guadiants
        assert sep != ":", f"ERROR in {self}: sep=':' is forbidden as it is the separator for multiple mutations."

        # Case: all single mutations DMS
        if mutations is None:
            mutations = target_sequence.list_all_single_mutations()
            as_in_pdb = False

        # Log
        self.logger.step(f"Evaluate DCA DeltaE scores for {len(mutations)} mutations.")

        # Translate mutations from PDB to Fasta conventions
        if as_in_pdb:
            self.logger.log(f" * convert mutations from PDB to Fasta format")
            mutations_as_fasta = []
            for mutation in mutations:
                try:
                    mutation_as_fasta = self.structure_sequence_alignment.convert_to_sequence_mutation(mutation)
                    mutations_as_fasta.append(mutation_as_fasta)
                except:
                    continue
            if len(mutations_as_fasta) == 0:
                raise ValueError(f"ERROR in {self}: in sdca.eval_mutations_table({format_str(str(mutations))}): all mutations failed to convert from PDB to Fasta format.")
            n_error = len(mutations) - len(mutations_as_fasta)
            if n_error > 0:
                self.logger.warning(f".eval_mutations_table({format_str(str(mutations))}): {n_error} / {len(mutations)} mutations failed to convert from PDB to Fasta format.")
            mutations = mutations_as_fasta

        # Guardian
        if not (isinstance(mutations, list) and len(mutations) > 0 and all([isinstance(m, str) for m in mutations])):
            correction_log = " -> input 'mutations' should be a non-empty list of mutations as strings (like ['M13G', 'M13G:H15k'])."
            raise ValueError(f"ERROR in {self}: in sdca.eval_mutations_table({format_str(str(mutations))}): invalid input mutations: \n{correction_log}")

        # Evalutate mutations list
        scores: List[Dict[str, Union[str, float]]] = []
        for mutation in mutations:
            mut_positions = [int(mut[1:-1])-1 for mut in mutation.split(":")]
            rsa_arr = [round(float(self.rsa_array[i]), 2) for i in mut_positions]
            plddt_arr = [round(float(self.plddt_array[i]), 2) for i in mut_positions]
            gap_ratios_arr = [round(float(self.dca_model.gap_ratios_array[i]), 2) for i in mut_positions]
            warnings = ":".join(self.structure_sequence_alignment.get_alignment_warnings_list(mut_positions))
            dE = self.eval_mutation(mutation, reweight_by_rsa=False, background_sequence=background_sequence)
            dE_rsa = self.eval_mutation(mutation, reweight_by_rsa=True, background_sequence=background_sequence)
            try:
                mutation_pdb = self.structure_sequence_alignment.convert_to_structure_mutation(mutation)
            except:
                mutation_pdb = ""
            mutation_scores = {
                "mutation_fasta": mutation,
                "mutation_pdb": mutation_pdb,
                "StructureDCA": float(dE),
                "RSA*StructureDCA": float(dE_rsa),
                "RSA": rsa_arr,
                "pLDDT": plddt_arr,
                "gap_ratio": gap_ratios_arr,
                "warnings": warnings,
            }
            scores.append(mutation_scores)

        # Round float values if required
        if round_digit is not None:
            for score in scores:
                for prop in ["StructureDCA", "RSA*StructureDCA"]:
                    score[prop] = round(score[prop], round_digit)

        # Format in a CSV dataframe
        if log_output_sample or save_path is not None:
            scores_csv = CSV(list(scores[0].keys()), name=self.name, sep=sep)
            for score_entry in scores:
                score_entry_copy = {k: v for k, v in score_entry.items()}
                for prop in ["RSA", "pLDDT", "gap_ratio"]: # post-process properties that may be lists before saving to .csv file
                    score_entry_copy[prop] = ":".join([f"{x:.2f}" for x in score_entry_copy[prop]])
                scores_csv.add_entry(score_entry_copy)

        # Log results
        if log_output_sample:
            round_digit_log = round_digit if round_digit is not None else 6
            try: # to handle when 'scores_csv.show' has not property 'no_color'
                no_color = not self.logger.use_colors
                scores_csv.show(n_entries=n_output_sample_lines, max_col_length=20, round_digit=round_digit_log, no_color=no_color)
            except:
                scores_csv.show(n_entries=n_output_sample_lines, max_col_length=20, round_digit=round_digit_log)

        # Save
        if save_path is not None:
            self.logger.log(f" * save scores to: '{save_path}'")
            scores_csv.write(save_path)

        # Return
        return scores
    
    def eval_positions_table(
            self,
            save_path: Union[None, str, Path]=None,
            round_digit: Union[None, int]=6,
            sep: str=",",
            log_output_sample: bool=False,
            n_output_sample_lines: int=10,
        ) -> List[Dict[str, Union[str, float]]]:
        """
        Evaluate DCA average positional score (Evolutionary Delta Energy, 'dE') for all MSA positions.
            -> dE > 0 means unfavorable / destabilizing positions to mutate
        
        Parameters:
            save_path (str, None): Path to a '.csv' file to save results.
            round_digit (int, 6): Parameter to round all numerical values.
            sep (str, ','): Separator of the '.csv' file.
            log_output_sample (bool, False): Log a sample of the generated output.
            n_output_sample_lines (int, 10): if log_output_sample, how many lines are logged
        
        Returns:
            List[Dict[str, Any]]: A list of dictionaries for each mutation containing properties
            - 'resid_fasta': residue ID as represented in the fasta format (like 'K16')
            - 'resid_pdb': residue ID as represented in the ATOM lines of the PDB (like 'KA16' where 'A' is the chain)
            - 'StructureDCA': average positional dE, delta evolutionary energy DCA score (dE = dh + dJ) of mutation
            - 'RSA*StructureDCA': average positional dE, delta evolutionary energy DCA score (dE = dh + dJ) of mutation, reweighted by RSA
            - 'RSA': RSA of residue
            - 'pLDDT': pLDDT of residue
            - 'gap_ratio': gap_ratio of residue
            - 'warning': warning tag if there is one
        """

        # Save path guardians
        save_path = str(save_path) if save_path is not None else None
        if save_path is not None:
            save_path = os.path.abspath(save_path)
            assert save_path.endswith(".csv"), f"ERROR in {self}: in sdca.eval_positions_table(): save_path='{save_path}' should be a '.csv' file."

        # Create output directory if it does not exist
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Log
        self.logger.step(f"Evaluate DCA DeltaE positional scores for {self.L} positions.")

        # Evalutate mutations list
        aas = [aa.one for aa in AminoAcid.get_all()]
        scores: List[Dict[str, Union[str, float]]] = []
        for i, wt_aa in enumerate(self.target_sequence.sequence):
            rsa = self.rsa_array[i]
            plddt = self.plddt_array[i]
            gap_ratio = self.dca_model.gap_ratios_array[i]
            warning = self.structure_sequence_alignment.get_alignment_warning(i)
            warning_str = "" if warning is None else warning
            positionid_fasta = str(i+1)
            dE = np.mean([
                self.eval_mutation(f"{wt_aa}{positionid_fasta}{mt_aa}", reweight_by_rsa=False)
                for mt_aa in aas
            ])
            dE_rsa = np.mean([
                self.eval_mutation(f"{wt_aa}{positionid_fasta}{mt_aa}", reweight_by_rsa=True)
                for mt_aa in aas
            ])
            resid_fasta = f"{wt_aa}{positionid_fasta}"
            positionid_pdb = self.structure_sequence_alignment.seq_2_str_residues.get(positionid_fasta)
            if positionid_pdb is not None:
                resid_pdb = wt_aa + positionid_pdb
            else:
                resid_pdb = ""
            mutation_scores = {
                "resid_fasta": resid_fasta,
                "resid_pdb": resid_pdb,
                "StructureDCA": round(float(dE), round_digit),
                "RSA*StructureDCA": round(float(dE_rsa), round_digit),
                "RSA": round(rsa, 2),
                "pLDDT": round(plddt, 2),
                "gap_ratio": round(gap_ratio, 2),
                "warning": warning_str,
            }
            scores.append(mutation_scores)

        # Format in a CSV dataframe (positions)
        if log_output_sample or save_path is not None:
            scores_csv = CSV(list(scores[0].keys()), name=self.name, sep=sep)
            for score_entry in scores:
                scores_csv.add_entry(score_entry)

        # Log results (positions)
        if log_output_sample:
            round_digit_log = round_digit if round_digit is not None else 6
            try: # to handle when 'scores_csv.show' has not property 'no_color'
                no_color = not self.logger.use_colors
                scores_csv.show(n_entries=n_output_sample_lines, max_col_length=20, round_digit=round_digit_log, no_color=no_color)
            except:
                scores_csv.show(n_entries=n_output_sample_lines, max_col_length=20, round_digit=round_digit_log)

        # Save (positions)
        if save_path is not None:
            self.logger.log(f" * save scores to: '{save_path}'")
            scores_csv.write(save_path)

        # Return (positions)
        return scores

    # Properties ---------------------------------------------------------------
    @classmethod
    def help(cls) -> None:
        """Log main usage (help) of StructureDCA."""

        # Get docstring
        doc_str = cls.__init__.__doc__

        # Title
        title = "Structure-informed DCA model of a multiple sequence alignment (MSA)."
        doc_str = doc_str.replace(title, f"{Logger.OKGREEN}{Logger.BOLD}{title}{Logger.ENDC}")

        # Inject arguments group titles
        argument_group_titles = [
            ("msa_path", "Input arguments"),
            ("distance_cutoff", "StructureDCA arguments"),
            ("ignore_hydrogen_atoms", "Structure arguments"),
            ("num_threads", "Execution arguments"),
            ("distance_cache_path", "Cache arguments"),
            ("verbose", "Logging arguments"),
        ]
        for first_group_argument, group_title in argument_group_titles:
            argument_in  = f"        {first_group_argument} :"
            argument_out = f"{Logger.BOLD}{group_title}{Logger.ENDC}\n        {first_group_argument} :"
            doc_str = doc_str.replace(argument_in, argument_out)

        # Color important arguments
        important_arguments_list = [
            "msa_path", "pdb_path", "chains",
            "distance_cutoff", "lambda_h", "lambda_J",
            "exclude_gaps", "min_seqid", "weights_seqid", "use_contacts_plddt_filter",
            "num_threads", "verbose",
        ]
        for important_argument in important_arguments_list:
            important_argument_in  = f" {important_argument} : "
            important_argument_out = f" {Logger.OKGREEN}{important_argument}{Logger.ENDC} : "
            doc_str = doc_str.replace(important_argument_in, important_argument_out)

        # Bold subtitles
        subtitles_list = [
            "Parameters", "Examples", "Attributes"
        ]
        for subtitle in subtitles_list:
            subtitle_in  = f"{subtitle}"
            subtitle_out = f"{Logger.BOLD}{subtitle}{Logger.ENDC}"
            doc_str = doc_str.replace(subtitle_in, subtitle_out, 1)

        # Process docstring
        doc_str = doc_str.replace("        ", "") # remove docstring indentations

        # Log
        print(doc_str)

    def __str__(self) -> str:
        return f"StructureDCA('{self.name}')"
        
    @property
    def msa_length(self) -> int:
        """MSA length -> length of target sequence (aliases 'msa_length', 'L')"""
        return len(self.target_sequence)
    
    @property
    def L(self) -> int:
        """MSA length -> length of target sequence (aliases 'msa_length', 'L')"""
        return len(self.target_sequence)
    
    @property
    def msa_depth(self) -> int:
        """MSA depth -> number of sequences in MSA (aliases 'msa_depth', 'N')"""
        return self.dca_model.msa_depth
    
    @property
    def N(self) -> int:
        """MSA depth -> number of sequences in MSA (aliases 'msa_depth', 'N')"""
        return self.dca_model.msa_depth
    
    @property
    def n_states(self) -> int:
        "21, number of possible states (20 aas and 1 gap) (aliases 'n_states', 'q')"
        return self.dca_model.N_STATES
    
    @property
    def q(self) -> int:
        "21, number of possible states (20 aas and 1 gap) (aliases 'n_states', 'q')"
        return self.dca_model.N_STATES
    
    @property
    def h(self) -> NDArray[np.float32]:
        """DCA fields coefficients h (L, q)"""
        return self.dca_model.h
    
    @property
    def J(self) -> SparseJ:
        """DCA couplings coefficients J (L, L, q, q)"""
        return self.dca_model.J
    
    @property
    def alignment(self) -> PairwiseAlignment:
        """Pairwise aligmnent between structure and sequence"""
        return self.structure_sequence_alignment.align

    @property
    def distance_matrix(self) -> NDArray[np.float32]:
        """Distance (L, L)-matrix on residues positions pairs in MSA target sequence"""
        return self.structure_sequence_alignment.distance_matrix
    
    @property
    def contacts(self) -> NDArray[np.bool_]:
        """Contacts (L, L)-matrix between residues positions pairs in MSA target sequence"""
        return self.dca_model.contacts

    @contacts.setter
    def contacts(self, contacts: NDArray[np.bool_]):
        self.dca_model.contacts = contacts
    
    @property
    def rsa_array(self) -> NDArray[np.float32]:
        """RSA (L)-array on residues positions in MSA target sequence"""
        return self.structure_sequence_alignment.rsa_array
    
    @property
    def plddt_array(self) -> NDArray[np.float32]:
        """pLDDT (or B-factor) (L)-array on residues positions in MSA target sequence"""
        return self.structure_sequence_alignment.plddt_array
    
    @property
    def gap_ratios_array(self) -> NDArray[np.float32]:
        """Gap ratios (L)-array on positions in MSA"""
        return self.dca_model.gap_ratios_array

    # Dependencies -------------------------------------------------------------
    def get_plddt_filter(self) -> NDArray[np.bool_]:
        """Returns a (L, L)-matrix where (i, j) is set to:
            - False when pLDDT at position i or j is < contacts_plddt_cutoff
            - except in a diagonal window where |i-j| <= contacts_plddt_keep_window
        """

        # Prevent pLDDT filter if 3D Structure is detected as experimental
        if self.use_contacts_plddt_filter:
            if self.structure.is_experimental():
                self.logger.warning(f"{self.structure} is detected to be experimental (by its 'EXPDTA' line) -> pLDDT filter {self.contacts_plddt_cutoff} is DISABLED.")
                self.use_contacts_plddt_filter = False
            elif self.structure.is_probably_experimental():
                self.logger.warning(f"{self.structure} is detected to be probably experimental (by its RSA vs. B-factor correlation)")
                self.logger.warning(f" -> if it is the case, you should disable pLDDT filter (currently use_contacts_plddt_filter='{self.use_contacts_plddt_filter}')")

        # Init
        p = self.contacts_plddt_cutoff
        w = self.contacts_plddt_keep_window
        L = self.L

        # Base case: if pLDDT filter is trivial
        if not self.use_contacts_plddt_filter or p <= 0.0:
            return np.ones((L, L), dtype=np.bool_)

        # Guardians
        assert p is not None, f"ERROR in {self}: use_contacts_plddt_filter is True but contacts_plddt_cutoff is None. If you want to disable pLDDT filter, set use_contacts_plddt_filter to False."
        assert 0.0 <= p <= 100.0, f"ERROR in {self}: contacts_plddt_cutoff={p} should be in [0, 100]."
        assert isinstance(w, int), f"ERROR in {self}: contacts_plddt_keep_window={w} should be an integer."
        assert w >= 0, f"ERROR in {self}: contacts_plddt_keep_window={w} should be positive."
        
        # Warning: contacts_plddt_cutoff is suspicious
        if 0.0 < p <= 1.0:
            self.logger.warning(f"suspicious value for contacts_plddt_cutoff={p:.1f}: pLDDT range is [0.0, 100.0] -> do you mean contacts_plddt_cutoff={p*100.0} ?")
        
        # Compute pLDDT filter
        plddt_filter_array = self.plddt_array >= p
        plddt_filter = np.outer(plddt_filter_array, plddt_filter_array)
        diag_filter = np.triu(np.tril(np.ones((L, L), dtype=np.bool_), w), -w)
        plddt_filter = plddt_filter | diag_filter

        # Log and return
        n_discarded_residues = L - np.sum(plddt_filter_array)
        self.logger.log(f" * pLDDT filter (plddt_cutoff={p}, plddt_keep_window={w}): {n_discarded_residues} / {L} discarded residues")
        return plddt_filter
