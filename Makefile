SHELL := /bin/bash

clean:
	@for file in ".ipynb_checkpoints" "*.egg-info" "__pycache__" ".pytest_cache" "build"; do \
	find -name  $$file | xargs rm -fr; \
done

install:
	@uv pip install  .

install-dev:
	@uv pip install -e .

test:
	@pytest
