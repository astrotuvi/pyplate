import xml.etree.ElementTree as ET

import pytest

from pyplate.process.extraction import read_sextractor_xml

# A row as SExtractor writes it for a plate whose OBJECT is
# "Veränd. in Cygnus" (S03384_y): the umlaut becomes an HTML entity
XML = (b'<?xml version="1.0" encoding="UTF-8"?>\n'
       b'<VOTABLE><TABLE><TR><TD>Ver&auml;nd. in Cygnus</TD>'
       b'<TD>a &amp; b &lt; c</TD><TD>&unknownentity;</TD></TR></TABLE></VOTABLE>\n')


def test_read_sextractor_xml_html_entities(tmp_path):
    fn = tmp_path / 'sex.xml'
    fn.write_bytes(XML)
    with pytest.raises(ET.ParseError):
        ET.parse(fn)
    cells = [td.text for td in read_sextractor_xml(str(fn)).iter('TD')]
    assert cells == ['Veränd. in Cygnus', 'a & b < c', '�']
