# Mở .docx bằng Word (COM), cập nhật mọi trường (SEQ, mục lục), lưu, xuất PDF (định dạng 17), in số trang.
# Dùng: powershell -ExecutionPolicy Bypass -File scripts\word_export_pdf.ps1 <file.docx>
param([Parameter(Mandatory = $true)][string]$Docx)
$src = (Resolve-Path $Docx).Path
$pdf = [IO.Path]::ChangeExtension($src, '.pdf')
$w = New-Object -ComObject Word.Application
$w.Visible = $false
try {
    $d = $w.Documents.Open($src, $false, $false)
    $null = $d.Fields.Update()
    foreach ($t in $d.TablesOfContents) { $null = $t.Update() }
    foreach ($t in $d.TablesOfFigures) { $null = $t.Update() }
    $d.Save()
    $pages = $d.ComputeStatistics(2)
    $d.SaveAs2($pdf, 17)
    $d.Close($false)
    "pages=$pages"
    "pdf=$pdf"
} finally { $w.Quit() }
