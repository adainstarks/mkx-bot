#!/bin/bash
# Run a query script against the analysed MK10 project (MK10_project.tar from
# ghidra_analyze.sbatch), restored on the node's local disk (Ghidra needs file
# locks, which hang on NFS). Output: /projects/was4g/mkx/ghidra/<OUT>.
#   sbatch -p research -w c6 --export=ALL,SCRIPT=DumpTypes.java,QUERY=type_queries.txt,OUT=types.txt hamilton/ghidra_query.sbatch
#SBATCH -J mkx-gquery
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 02:00:00
#SBATCH -o /projects/was4g/mkx/logs/gquery_%j.log
main() {
    set -e
    M=/projects/was4g/mkx
    G=$M/tools/ghidra_12.0.3_PUBLIC
    export JAVA_HOME=$(ls -d $M/tools/jdk-21* | head -1)
    export PATH=$JAVA_HOME/bin:$PATH
    W=/scratch/was4g_mkx_gquery
    [ -d /scratch ] || W=/dev/shm/was4g_mkx_gquery
    rm -rf $W && mkdir -p $W
    trap 'rm -rf $W' EXIT
    echo "node $(hostname), work dir $W"; date
    tar xf $M/ghidra/MK10_project.tar -C $W
    $G/support/analyzeHeadless $W MK10 -process MK10.exe -noanalysis -readOnly \
        -scriptPath $M/code/hamilton \
        -postScript $SCRIPT $M/code/hamilton/$QUERY $M/ghidra/$OUT \
        -log $M/logs/gquery_analysis.log -scriptlog $M/logs/gquery_scripts.log
    date
}
main "$@"; exit
