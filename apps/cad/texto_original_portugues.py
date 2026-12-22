# Referência comentada das linhas em português substituídas na tradução.
# Este arquivo não é importado pelo aplicativo.
# MODEL_UNAVAILABLE = "Não foi possível disponibilizar o modelo. Procure a equipe responsável."
#         '<div class="arteria-brand-line">Inteligência Vascular Retiniana</div></div>'
#             '<div class="arteria-sidebar-note">Apoio à avaliação profissional<br>'
#             'Não substitui o exame diagnóstico.</div>'
#     st.title("Sobre o Arteria", anchor=False)
#                 "O Arteria foi desenvolvido em um Trabalho de Conclusão de Curso (TCC) que "
#                 "investiga se fotografias do fundo dos dois olhos ajudam a identificar pacientes "
#                 "com espessamento da parede das carótidas. A retina permite observar pequenos "
#                 "vasos sanguíneos, o que motivou a investigação de uma possível relação entre "
#                 "os padrões dessas imagens e a medida obtida no ultrassom. O trabalho comparou "
#                 "diferentes redes neurais e avaliou se acrescentar idade e gênero às imagens "
#                 "ajudava na classificação."
#             st.header("O que é espessamento carotídeo?", anchor=False)
#                 "As carótidas são artérias do pescoço que levam sangue ao cérebro. A espessura "
#                 "íntima-média carotídea (CIMT, na sigla em inglês) é a medida conjunta das "
#                 "duas camadas internas da parede da artéria. Essa medida pode ser obtida por "
#                 "ultrassonografia e estudada como um marcador de saúde vascular. Espessamento "
#                 "da parede não significa, por si só, presença de placa ou estreitamento da artéria."
#             st.header("Quais exames foram usados no estudo?", anchor=False)
#                 "O TCC utilizou a base pública **China-Fundus-CIMT**, que reúne dados de 2.903 "
#                 "pacientes, com fotografias dos dois olhos, medidas de CIMT e informações de "
#                 "idade e gênero. Os dois exames tiveram papéis diferentes:\n\n"
#                 "- **Retinografia:** é a fotografia do fundo do olho, que mostra a retina e "
#                 "seus vasos. As fotos do olho direito (OD) e do olho esquerdo (OE) foram as "
#                 "imagens analisadas pelo modelo.\n"
#                 "- **Ultrassonografia das carótidas:** os laudos forneceram a medida em "
#                 "milímetros que serviu de referência no treinamento e na avaliação. "
#                 "No TCC, medidas a partir de **0,9 mm** foram classificadas como espessamento. "
#             st.header("Como o Arteria analisa as imagens?", anchor=False)
#                 "Em uma nova análise, o sistema prepara as duas fotografias e usa a mesma "
#                 "rede neural para extrair informações de cada olho. Depois, reúne as "
#                 "informações dos dois olhos com a idade e o gênero informados e gera uma "
#                 "pontuação de 0% a 100%. O sistema não recebe imagens de ultrassom nem mede "
#                 "a espessura da carótida em milímetros."
#                 f"A partir de **{cutoff}**, o sistema apresenta **indicação de espessamento "
#                 f"carotídeo**. Abaixo de **{cutoff}**, apresenta **sem indicação de espessamento "
#                 "carotídeo**, o que não descarta a condição. Esse ponto de corte se aplica à "
#                 "pontuação do modelo, não à medida do ultrassom. "
#             st.header("Limites e privacidade", anchor=False)
#                 f"{PROFESSIONAL_NOTE} O Arteria não substitui a ultrassonografia nem "
#                 "a avaliação clínica. O desempenho em outras populações e com outros "
#                 "equipamentos requer validação externa. Se a tela indicar que o modelo não "
#                 "foi treinado, a pontuação não deve ser usada na avaliação de pacientes."
#                 "Use apenas imagens autorizadas. O sistema não mantém histórico nem salva "
#                 "imagens ou resultados. É possível baixar o relatório em PDF ao final da análise."
#             st.header("Referências", anchor=False)
#                 "- [Artigo que descreve a base China-Fundus-CIMT](https://doi.org/10.1038/s41597-025-04930-z)\n"
#                 "- [Recomendações brasileiras sobre ultrassonografia das carótidas e vertebrais]"
#             page_title="Arteria | Inteligência Vascular Retiniana",
#     analysis = st.Page(_analysis, title="Nova análise", default=True)
#     about = st.Page(_about, title="Sobre", url_path="sobre")
#     st.html('<div class="arteria-kicker">Análise bilateral</div>')
#     st.title("Nova análise", anchor=False)
#         '<div class="arteria-lead">Avaliação de sinais de espessamento carotídeo '
#         'a partir de imagens da retina.</div>'
#             with st.spinner("Preparando o modelo para análise. Aguarde…"):
#         st.error("A configuração do sistema não está disponível. Procure a equipe responsável.")
#         st.error("Não foi possível abrir a configuração do sistema. Procure a equipe responsável.")
#             st.subheader("Dados do paciente", anchor=False)
#                 "Nome do paciente", max_chars=120,
#                 placeholder="Informe o nome",
#                 help="Usado apenas no PDF. O nome não é enviado ao modelo nem salvo em histórico.",
#                     "Idade (anos)", min_value=0, value=None, step=1,
#                     placeholder="Informe a idade",
#                     "Gênero", options=["Feminino", "Masculino"], index=None,
#                     placeholder="Selecione uma opção",
#             st.subheader("Retinografias bilaterais", anchor=False)
#                 "Envie duas imagens brutas do mesmo paciente. "
#                 "JPEG ou PNG, até 12 MB e 16 megapixels por imagem."
#                 left = st.file_uploader("Olho esquerdo (OE)", type=["jpg", "jpeg", "png"], key="oe")
#                 right = st.file_uploader("Olho direito (OD)", type=["jpg", "jpeg", "png"], key="od")
#         submitted = st.form_submit_button("Realizar análise", type="primary", width="stretch")
#     st.caption("Os dados do paciente, as imagens e os resultados não ficam salvos em histórico. O PDF baixado contém informações pessoais.")
#         st.error("Informe o nome do paciente para identificar o relatório.")
#         st.error("Envie uma imagem para cada olho antes de processar.")
#     gender_code = {"Feminino": 0, "Masculino": 1}.get(gender)
#         with st.spinner("Analisando as imagens…"):
#         st.subheader("Imagens usadas na análise", anchor=False)
#             st.image(case.right_preview, caption="Olho direito (OD)", width="stretch")
#             st.image(case.left_preview, caption="Olho esquerdo (OE)", width="stretch")
#         st.subheader("Resultado da análise", anchor=False)
#                 "A idade informada está fora da faixa usada no treinamento. "
#                 "O desempenho do modelo para essa idade não foi verificado."
#             "Baixar relatório em PDF",
#     main()
#         raise CADInputError(f"Envie uma imagem para o {eye}.")
#         raise CADInputError(f"A imagem do {eye} excede o limite de 12 MB.")
#                 raise CADInputError(f"A imagem do {eye} excede 16 megapixels.")
#                 raise CADInputError(f"A imagem do {eye} deve ter apenas um quadro.")
#             f"Não foi possível ler a imagem do {eye}. Envie um JPEG ou PNG válido."
#         raise CADInputError("Informe uma idade válida, igual ou maior que zero.")
#         raise CADInputError("Selecione uma das categorias de gênero usadas no estudo.")
#         raise CADInputError("As duas imagens são idênticas. Confira se enviou uma para cada olho.")
#     left_source = _decode_image(left_bytes, "olho esquerdo (OE)")
#     right_source = _decode_image(right_bytes, "olho direito (OD)")
#     pdf.setTitle("Arteria - Relatório de análise bilateral")
#     label("Inteligência Vascular Retiniana", margin + 51, height - 75, 9.5, color=deep)
#     pdf.drawCentredString(width / 2, 718, "Relatório de análise bilateral")
#     pdf.drawCentredString(width / 2, 700, "Sistema de apoio à avaliação profissional")
#         label("Modelo não treinado: não utilizar na avaliação de pacientes.",
#     label("Dados do paciente", margin, 654, 14, bold=True)
#     name = " ".join((patient_name or "Não informado").split())
#         raise ValueError("O nome do paciente deve ter até 120 caracteres.")
#         f"Nome: {escape(name)}",
#     age_text = "Não informada" if patient_age is None else f"{patient_age:g} anos"
#     label(f"Idade: {age_text}", margin, demographics_y, 10.5)
#     label(f"Gênero: {patient_gender or 'Não informado'}", margin + 200, demographics_y, 10.5)
#     label("Imagens usadas na análise", margin, images_heading_y, 14, bold=True)
#     label("Retinografias após o preparo das imagens pelo sistema.", margin, images_heading_y - 17, 10)
#     for index, (image, eye) in enumerate(((left, "Olho esquerdo (OE)"), (right, "Olho direito (OD)"))):
#     label("Resultado da análise", x, 251, 14, bold=True)
#     label("Documento com dados pessoais. Compartilhe apenas com pessoas autorizadas.",
# SCORE_LABEL = "Pontuação para espessamento"
# PROFESSIONAL_NOTE = "Resultado de apoio à avaliação profissional."
# SCORE_NOTE = "A porcentagem não representa a chance de o paciente ter espessamento."
# UNTRAINED_NOTE = "O modelo ainda não foi treinado. Não use este resultado na avaliação de pacientes."
#         raise ValueError("A pontuação deve estar entre 0 e 1.")
#     cutoff_percent = f"{cutoff:g}%".replace(".", ",")
#         percent = f"{cutoff:.1f}%".replace(".", ",")
#         relation = "No ponto de corte"
#         relation = "Acima do ponto de corte" if meets_cutoff else "Abaixo do ponto de corte"
#                 percent = rounded.replace(".", ",") + "%"
#             percent = ("Mais de " if meets_cutoff else "Menos de ") + cutoff_percent
#         "Indicação de espessamento carotídeo"
#         if meets_cutoff else "Sem indicação de espessamento carotídeo"
#         percent=percent, value=value, cutoff=cutoff, cutoff_label=f"Ponto de corte: {cutoff_percent}",
