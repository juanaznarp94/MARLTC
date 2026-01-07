import os

import git


def get_repo_path(path: os.PathLike) -> os.PathLike:
    repo = git.Repo(os.getcwd(), search_parent_directories=True)
    return os.path.join(repo.working_dir, path)
