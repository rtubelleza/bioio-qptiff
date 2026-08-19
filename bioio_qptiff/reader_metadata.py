#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import List

import bioio_base.reader_metadata

###############################################################################


class ReaderMetadata(bioio_base.reader_metadata.ReaderMetadata):
    """
    Notes
    -----
    Defines metadata for the reader itself (not the image read),
    such as supported file extensions.
    """

    @staticmethod
    def get_supported_extensions() -> List[str]:
        """
        Return a list of file extensions this plugin supports reading.

        Deliberately ``qptiff`` only. Generic ``.tif`` / ``.tiff`` / ``.lsm``
        are already served by ``bioio-tifffile`` and ``bioio-ome-tiff``;
        claiming them here would make plugin resolution ambiguous whenever more
        than one of those is installed alongside this plugin.
        """
        return ["qptiff"]

    @staticmethod
    def get_reader() -> bioio_base.reader.Reader:
        """
        Return the reader this plugin represents
        """
        from .reader import Reader

        return Reader
