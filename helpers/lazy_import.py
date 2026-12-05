"""Import-on-first-use module proxies.

matplotlib, geopy and scipy.signal/ndimage were imported at module top by
helpers.helpers / core.test_polyphase, which every Ray worker imports. A
worker never plots or geolocates, yet paid ~70 MB each for them (139 MB ->
70 MB process footprint after imports, measured 2026-11-14). The names stay
defined exactly as before (`plt`, `geopy`, `sg`, ...); the real import
happens the first time an attribute is read.
"""
import importlib
import os


class LazyModule(object):
	def __init__(self, name, submodules=()):
		self.__dict__['_lazy_name'] = name
		self.__dict__['_lazy_subs'] = tuple(submodules)
		self.__dict__['_lazy_mod'] = None
		if os.environ.get('SCULPTOR_EAGER_IMPORTS', '0') == '1':
			try:
				self._lazy_load()   # old behaviour: pay for the import up front
			except ImportError:
				pass

	def _lazy_load(self):
		mod = self.__dict__['_lazy_mod']
		if mod is None:
			mod = importlib.import_module(self.__dict__['_lazy_name'])
			for sub in self.__dict__['_lazy_subs']:
				importlib.import_module(self.__dict__['_lazy_name'] + '.' + sub)
			self.__dict__['_lazy_mod'] = mod
		return mod

	def __getattr__(self, attr):
		return getattr(self._lazy_load(), attr)

	def __setattr__(self, attr, value):
		setattr(self._lazy_load(), attr, value)

	def __dir__(self):
		return dir(self._lazy_load())

	def __repr__(self):
		return '<LazyModule {}{}>'.format(
			self.__dict__['_lazy_name'],
			'' if self.__dict__['_lazy_mod'] is None else ' (loaded)')


def lazy_attr(module_name, attr):
	"""A callable that imports module_name.attr on first call."""
	def _call(*args, **kwargs):
		return getattr(importlib.import_module(module_name), attr)(*args, **kwargs)
	_call.__name__ = attr
	return _call
