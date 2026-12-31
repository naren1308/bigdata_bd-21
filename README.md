# BD-21  -  Explanation stability and global summaries across partitions

[Offline report](research/BD-21.html) (download and open in a browser) · [Research report](research/REPORT.md)  -  [Analyst cards](research/cards.md)  -  [Reproduction guide](RUNS.md)

Run the pipeline with Python 3.11, Java 17, and the project requirements. Use an empty results directory on a new machine. The driver resumes saved model checkpoints. Keep each dataset split and model configuration immutable throughout a run.

~~~powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python run_pipeline.py all
~~~
For a finished workspace, use the check command to verify the available artifacts. The release command enforces the entire matrix.

~~~powershell
.venv/Scripts/python run_pipeline.py check
.venv/Scripts/python run_pipeline.py release
~~~
The local classifiers in study.py belong to the pilot study. The report reads only the paired Spark results under results/mllib. The original Review 1 dependency list is in requirements-pilot.txt.