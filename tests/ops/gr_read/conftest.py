# SPDX-License-Identifier: MIT
"""Keep GRRead collection and Torch default-device state isolated."""

import pytest

collect_ignore = ["results", "experiments"]


def pytest_addoption(parser):
	parser.addoption('--fp64-prefill-diagnostics', action='store_true',
	                 help='run the additional FP64 prefill boundary probes (not the original acceptance standard)')


def pytest_configure(config):
	config.addinivalue_line('markers', 'fp64_prefill_diagnostic: additional independent FP64 prefill boundary probe')


def pytest_collection_modifyitems(config, items):
	if not config.getoption('--fp64-prefill-diagnostics'):
		marker = pytest.mark.skip(reason='additional FP64 diagnostic; enable --fp64-prefill-diagnostics explicitly')
		for item in items:
			if 'fp64_prefill_diagnostic' in item.keywords:
				item.add_marker(marker)


@pytest.fixture(autouse=True)
def _isolate_default_device():
	torch = pytest.importorskip("torch")
	from torch.utils import _device

	# Other suites set a DeviceContext during collection. Torch 2.9 cannot
	# compile Tensor.unflatten under it, even when the default device is CPU.
	previous = _device.CURRENT_DEVICE
	torch.set_default_device(None)
	try:
		yield
	finally:
		torch.set_default_device(previous)
