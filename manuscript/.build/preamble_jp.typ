#set text(font: ("Noto Sans JP", "DejaVu Sans"), lang: "ja")
#set par(justify: true)
#show figure: set block(breakable: true)
#set table(inset: 5pt)
#show table: set par(justify: false)
#show figure.caption: set text(size: 0.9em)
#show figure.caption: set par(justify: true, leading: 0.55em)
// Only the Regular weight of the Japanese font is available, so bold would otherwise be
// indistinguishable from body text. A hairline stroke stands in for it.
#show strong: set text(stroke: 0.022em)
// Inline code is one unbreakable atom and overflows narrow table columns; give it break points.
#show raw.where(block: false): it => {
  show "_": "_" + sym.zws
  show "[": sym.zws + "["
  show ".": "." + sym.zws
  show "/": "/" + sym.zws
  it
}
