#!/bin/bash
# Full Ghidra analysis of MK10.exe with its PDB, then decompile the functions in
# decompile_list.txt. The Ghidra project needs file locks, which hang on
# /projects (NFS), so it is built on the node's local /scratch and copied back
# as one tar at the end.
#   sbatch -p research-legacy-gpu -w c1 hamilton/ghidra_analyze.sbatch
#SBATCH -J mkx-ghidra
#SBATCH -c 20
#SBATCH --mem=56G
#SBATCH -t 1-00:00:00
#SBATCH -o /projects/was4g/mkx/logs/ghidra_%j.log
main() {
    set -e
    M=/projects/was4g/mkx
    G=$M/tools/ghidra_12.0.3_PUBLIC
    export JAVA_HOME=$(ls -d $M/tools/jdk-21* | head -1)
    export PATH=$JAVA_HOME/bin:$PATH
    W=/scratch/was4g_mkx_ghidra
    [ -d /scratch ] || W=/dev/shm/was4g_mkx_ghidra
    rm -rf $W && mkdir -p $W
    trap 'rm -rf $W' EXIT
    cp $M/ghidra/MK10.exe $M/ghidra/MK10.pdb $W/
    echo "node $(hostname), work dir $W, java $(java -version 2>&1 | head -1)"
    date
    $G/support/analyzeHeadless $W MK10 -import $W/MK10.exe \
        -scriptPath $M/code/hamilton \
        -preScript SetPdb.java $W/MK10.pdb \
        -postScript DecompileList.java $M/code/hamilton/decompile_list.txt $M/ghidra/decomp \
        -max-cpu 20 -analysisTimeoutPerFile 86000 \
        -log $M/logs/ghidra_analysis.log -scriptlog $M/logs/ghidra_scripts.log
    date
    tar cf $M/ghidra/MK10_project.tar -C $W MK10.gpr MK10.rep
    ls -la $M/ghidra
}
main "$@"; exit
