# Python Virtual Environments (`venv`)

A Python virtual environment is an isolated Python workspace for a
particular project. It lets each project install and manage its own
packages and package versions without interfering with other projects or
your global Python installation.

## 1. Why use a virtual environment?

Imagine you have three projects:

-   Project A requires NumPy 1.x.
-   Project B requires NumPy 2.x.
-   Project C uses a different set of packages.

Installing everything globally can create dependency conflicts. A
virtual environment gives each project its own isolated package
directory.

Benefits:

1.  **Dependency isolation:** Projects can use different package
    versions.
2.  **Fewer conflicts:** Installing a package for one project does not
    change another project's environment.
3.  **Reproducibility:** You can record dependencies and reinstall them
    later.
4.  **Clean global Python:** Project packages stay out of the global
    installation.
5.  **Easy cleanup:** You can delete an environment and recreate it when
    needed.

## 2. Create a project

In your macOS terminal:

``` bash
mkdir python-venv-practice
cd python-venv-practice
```

## 3. Create a virtual environment

``` bash
python3 -m venv .venv
```

What each part means:

  Part        Meaning
  ----------- ----------------------------------------------
  `python3`   Run the Python 3 interpreter
  `-m`        Run a Python module as a script
  `venv`      Python's built-in virtual environment module
  `.venv`     Name of the environment directory

`.venv` is a common name. The leading dot makes the directory hidden by
default on macOS and Linux.

Your project now looks like this:

``` text
python-venv-practice/
└── .venv/
    ├── bin/
    ├── include/
    ├── lib/
    └── pyvenv.cfg
```

Do not edit files inside `.venv` manually.

## 4. Activate the environment

For macOS or Linux using Bash or Zsh:

``` bash
source .venv/bin/activate
```

Your terminal prompt should now begin with something similar to:

``` text
(.venv) mac@MacBook-Pro python-venv-practice %
```

The `(.venv)` prefix indicates that the environment is active in this
terminal session.

### Verify the active Python interpreter

``` bash
which python
```

The path should end with:

``` text
python-venv-practice/.venv/bin/python
```

Also check:

``` bash
python --version
python -m pip --version
```

The Python and pip paths should point inside `.venv`.

## 5. Install packages in the environment

With the environment activated, install packages:

``` bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Prefer `python -m pip` to plain `pip`. It runs pip through the Python
interpreter currently selected by your terminal, reducing the chance of
installing packages into the wrong environment.

List installed packages:

``` bash
python -m pip list
```

Show package details:

``` bash
python -m pip show numpy
```

## 6. Save dependencies in `requirements.txt`

A requirements file records the packages and versions used by your
project.

Create or update it with:

``` bash
python -m pip freeze > requirements.txt
```

Example contents (versions are illustrative):

``` text
numpy==2.2.0
pandas==2.2.3
matplotlib==3.10.0
```

To install the recorded dependencies in another environment:

``` bash
python -m pip install -r requirements.txt
```

This helps another developer reproduce your project's Python package
setup.

## 7. Deactivate the environment

When you finish working:

``` bash
deactivate
```

This returns your terminal to its previous Python environment. It does
**not** delete the virtual environment or its installed packages.

To use the project again later:

``` bash
cd python-venv-practice
source .venv/bin/activate
```

## 8. Use a virtual environment with Jupyter Notebook

Activate your environment, then install Jupyter and the IPython kernel:

``` bash
python -m pip install jupyter ipykernel
```

Register the environment as a Jupyter kernel:

``` bash
python -m ipykernel install --user --name=python-venv-practice --display-name "Python (venv practice)"
```

Start Jupyter:

``` bash
jupyter notebook
```

In the notebook's kernel menu, select **Python (venv practice)**. This
makes the notebook use the interpreter and packages from this
environment.

To confirm from a notebook cell:

``` python
import sys
print(sys.executable)
```

The printed path should contain `.venv`.

## 9. Recommended project structure

For a small machine learning project:

``` text
ml-playground/
├── .venv/
├── notebooks/
│   ├── numpy.ipynb
│   ├── pandas.ipynb
│   └── matplotlib.ipynb
├── src/
│   └── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

Add these entries to `.gitignore`:

``` gitignore
# Virtual environments
.venv/
venv/

# Python generated files
__pycache__/
*.py[cod]

# Jupyter generated files
.ipynb_checkpoints/
```

**Do not commit `.venv` to Git.** It can be recreated from your
`requirements.txt`. Commit the requirements file instead.

## 10. Common commands cheat sheet

  ---------------------------------------------------------------------------------
  Command                                       Purpose
  --------------------------------------------- -----------------------------------
  `python3 -m venv .venv`                       Create an environment

  `source .venv/bin/activate`                   Activate it on macOS/Linux

  `deactivate`                                  Deactivate it

  `which python`                                Show the active Python executable

  `python --version`                            Show the Python version

  `python -m pip install numpy`                 Install a package

  `python -m pip list`                          List installed packages

  `python -m pip show numpy`                    Show package information

  `python -m pip freeze`                        Print installed packages with
                                                versions

  `python -m pip freeze > requirements.txt`     Save dependencies

  `python -m pip install -r requirements.txt`   Install dependencies from a file

  `rm -rf .venv`                                Delete the environment directory
  ---------------------------------------------------------------------------------

Use `rm -rf .venv` carefully: it permanently removes that environment
and its installed packages. Make sure the path is correct before running
it.

## 11. Common questions

### Does creating a virtual environment install another copy of Python?

A virtual environment creates an isolated Python environment using a
base Python installation. It provides its own interpreter entry points
and package directories. It does not normally require downloading a
completely separate Python installation.

### Do I need to activate the environment every time?

You need to activate it in each new terminal session before running
project commands that should use that environment. Some IDEs, including
VS Code, can select the environment for you.

### Can two projects use different Python package versions?

Yes. Each project can have its own virtual environment and independently
installed package versions.

### Should I upload `.venv` to GitHub?

No. Add `.venv/` to `.gitignore` and share `requirements.txt` instead.

### Is `venv` the same as `pip`?

No:

-   `venv` creates an isolated Python environment.
-   `pip` installs and manages Python packages in the selected
    environment.

## 12. Practical exercise

Complete these tasks in your terminal:

1.  Create a folder named `python-venv-practice`.
2.  Create a `.venv` environment inside it.
3.  Activate the environment.
4.  Run `which python` and check that the path points inside `.venv`.
5.  Install NumPy and Pandas.
6.  Run `python -m pip list`.
7.  Generate `requirements.txt`.
8.  Deactivate the environment.
9.  Activate it again and confirm that the installed packages are still
    available.

### Quick knowledge check

1.  What problem does a virtual environment solve?
2.  What does `python3 -m venv .venv` do?
3.  What changes when you activate an environment?
4.  Why is `python -m pip install ...` useful?
5.  What is the purpose of `requirements.txt`?
6.  Why should `.venv/` be included in `.gitignore`?

## Key takeaway

Create one virtual environment per Python project, activate it before
installing or running project dependencies, record dependencies in
`requirements.txt`, and keep the environment directory out of Git.
